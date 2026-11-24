"""Bot oyunlarından ortak şemada veri üretir (Catanatron, GPL-3.0, yerel kütüphane).

python -m simulate --games 20000 --out ../data/sim/games.csv --max-hours 8      (src/ içinden)

Harita kuruluşu oyun başına seçilir: %20 tamamen rastgele, %40 kitap sarmalı, %40 rastgele + kırmızı sayı
kuralı (6 ve 8 yan yana gelirse harita yeniden üretilir). Böylece kuruluş biçiminin kazanmaya etkisi de ölçülür.

Her oyunda 4 koltuğun başlangıç yerini iki politikadan biri seçer (bot / en çok pip). Rastgele seçim
20 oyunluk denemede hiç kazanmadı; modeli kolaylaştırıp sonucu şişireceği için çıkarıldı. Oyunun geri kalanını hep aynı bot (ValueFunction) oynar. Her oyun bitince
4 satır diske yazılır; aynı komut kaldığı yerden sürer (Ctrl+C güvenli).
"""

import argparse
import csv
import ctypes
import os
import random
import subprocess
import sys
import time

from catanatron.game import Game
from catanatron.models.enums import ActionType, DEVELOPMENT_CARDS  # noqa: F401
from catanatron.models.map import BASE_MAP_TEMPLATE, CatanMap
from catanatron.models.player import Color, Player
from catanatron.models.tiles import LandTile
from catanatron.players.value import ValueFunctionPlayer
from catanatron.state_functions import get_actual_victory_points

from schema import COLUMNS, PIPS, RESOURCES

COLORS = [Color.RED, Color.BLUE, Color.ORANGE, Color.WHITE]
CODE = {"WOOD": "L", "BRICK": "C", "WHEAT": "W", "ORE": "O", "SHEEP": "S"}
MAP_MODES = (("random", 0.2), ("official", 0.6), ("red_rule", 1.0))  # birikimli oranlar: %20 / %40 / %40
POLICIES = ["bot", "bot", "pips"]  # üçte ikisi botun kendi seçimi; rastgele seçim hiç kazanmadığı için yok


class PlacementPlayer(Player):
    """Başlangıç köylerini politika seçer, diğer her kararı iç bot verir."""

    def __init__(self, inner, policy, rng):
        super().__init__(inner.color)
        self.inner, self.policy, self.rng = inner, policy, rng

    def decide(self, game, playable_actions):
        if game.state.is_initial_build_phase:
            builds = [a for a in playable_actions if a.action_type == ActionType.BUILD_SETTLEMENT]
            if builds:
                prod = game.state.board.map.node_production
                return max(builds, key=lambda a: (sum(prod[a.value].values()), -a.value))
        return self.inner.decide(game, playable_actions)


def settlement_pairs(m, node):
    """Köyün değdiği alanlar, insan verisiyle aynı biçimde: karolar, varsa liman, kalanı deniz."""
    pairs = [(t.number or 0, CODE.get(t.resource, "D")) for t in m.adjacent_tiles[node]]
    for resource, nodes in m.port_nodes.items():
        if node in nodes and len(pairs) < 3:
            pairs.append((0, "3G" if resource is None else "2" + CODE[resource]))
    pairs += [(0, "B")] * (3 - len(pairs))
    return pairs[:3]


def _neighbors(c):
    x, y, z = c
    return [(x + 1, y - 1, z), (x - 1, y + 1, z), (x + 1, y, z - 1), (x - 1, y, z + 1), (x, y + 1, z - 1), (x, y - 1, z + 1)]


def red_adjacent(m):
    red = {c for c, t in m.tiles.items() if isinstance(t, LandTile) and t.number in (6, 8)}
    return any(n in red for c in red for n in _neighbors(c))


def build_map(game_id):
    """Oyunun kuruluş biçimi ve haritası; aynı oyun kimliği hep aynı haritayı verir."""
    u = random.Random(f"mode-{game_id}").random()
    mode = next(name for name, edge in MAP_MODES if u < edge)
    seed = 100_000 + game_id
    while True:
        m = CatanMap.from_template(BASE_MAP_TEMPLATE, "official_spiral" if mode == "official" else "random",
                                   rng=random.Random(seed))
        if mode != "red_rule" or not red_adjacent(m):
            return mode, seed, m
        seed += 1_000_000  # kural bozulduysa başka tohumla yeniden üret


def board_pips(m):
    totals = dict.fromkeys(RESOURCES, 0)
    for t in m.land_tiles.values():
        if t.resource:
            totals[CODE[t.resource]] += PIPS.get(t.number, 0)
    return totals


def dice_counts(game):
    """İşlem kaydındaki her ROLL'un sonucu (iki zar) → toplamların sayısı."""
    counts = dict.fromkeys(range(2, 13), 0)
    for record in game.state.action_records:
        if record.action.action_type == ActionType.ROLL:
            counts[sum(record.result)] += 1
    return counts


def end_state(game, color, seat):
    ps, key = game.state.player_state, f"P{seat - 1}"
    on_board = [b for _, (c, b) in game.state.board.buildings.items() if c == color]
    return {"end_settlements": sum(b == "SETTLEMENT" for b in on_board),
            "end_cities": sum(b == "CITY" for b in on_board),
            "end_roads": 15 - ps[f"{key}_ROADS_AVAILABLE"],
            "end_longest_road": int(ps[f"{key}_HAS_ROAD"]),
            "end_largest_army": int(ps[f"{key}_HAS_ARMY"]),
            "end_knights": ps[f"{key}_PLAYED_KNIGHT"],
            "end_vp_cards": ps[f"{key}_VICTORY_POINT_IN_HAND"],
            "end_road_length": ps[f"{key}_LONGEST_ROAD_LENGTH"]}


def new_game(game_id):
    """Oyunu kurar ama oynatmaz; aynı kimlik hep aynı oyunu verir (board_context bunu kullanır)."""
    rng = random.Random(game_id)
    mode, map_seed, m = build_map(game_id)
    policies = {c: rng.choice(POLICIES) for c in COLORS}
    players = [ValueFunctionPlayer(c) if policies[c] == "bot" else
               PlacementPlayer(ValueFunctionPlayer(c), policies[c], random.Random(rng.random())) for c in COLORS]
    return Game(players, seed=game_id, catan_map=m), mode, map_seed, m, policies


def play(game_id):
    game, mode, map_seed, m, policies = new_game(game_id)
    game_seed = game_id
    game.play()
    first_two = {}
    for node, (color, _) in list(game.state.board.buildings.items())[:8]:  # ilk 8 bina = başlangıç köyleri
        first_two.setdefault(color, []).append(node)
    winner = game.winning_color()
    totals = board_pips(m)
    best_spot = round(max(sum(p.values()) for p in m.node_production.values()) * 36)
    dice = {f"dice_{n}": v for n, v in dice_counts(game).items()}
    rows = []
    for seat, color in enumerate(game.state.colors, 1):
        row = {"source": "sim", "game_id": f"s{game_id}", "seat": seat,
               "points": get_actual_victory_points(game.state, color),
               "won": int(color == winner), "finished": int(winner is not None),
               "map_mode": mode, "map_seed": map_seed, "game_seed": game_seed, "policy": policies[color],
               "turns": game.state.num_turns}
        for s, node in enumerate(first_two[color], 1):
            for i, (n, code) in enumerate(settlement_pairs(m, node), 1):
                row[f"s{s}_n{i}"], row[f"s{s}_r{i}"] = n, code
        row.update({f"board_pips_{r}": v for r, v in totals.items()})
        row.update({"board_best_spot": best_spot, "board_red_adjacent": int(red_adjacent(m))})
        row.update(dice)
        row.update(end_state(game, color, seat))
        rows.append(row)
    return rows


def recover(path):
    """Biten oyunların kimlikleri. Yarım yazılmış satır ya da 4 satırı tamamlanmamış oyun varsa (süreç yazarken
    öldüyse) dosyadan atılır; o oyun yeniden oynanır."""
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    by_game = {}
    for r in rows:
        if None in r or any(v is None for v in r.values()) or not r.get("game_id"):
            continue  # yarım satır
        by_game.setdefault(r["game_id"], []).append(r)
    good = {g: rs for g, rs in by_game.items() if len(rs) == 4}
    kept = sum(len(rs) for rs in good.values())
    if kept != len(rows):
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, COLUMNS)
            w.writeheader()
            for rs in good.values():
                w.writerows(rs)
        os.replace(tmp, path)
        print(f"onarım: {len(rows) - kept} eksik satır atıldı, o oyunlar yeniden oynanacak", flush=True)
    return {int(g[1:]) for g in good}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=20000)
    ap.add_argument("--out", default="../data/sim/games.csv")
    ap.add_argument("--max-hours", type=float, default=8.0)
    a = ap.parse_args(argv)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = recover(a.out)
    todo = [g for g in range(1, a.games + 1) if g not in done]
    print(f"toplam {a.games} oyun, biten {len(done)}, kalan {len(todo)}", flush=True)
    if os.name == "nt":  # bilgisayar uyumasın (ayar değiştirmez, çıkışta geri alınır)
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    start, deadline = time.time(), time.time() + a.max_hours * 3600
    new = not os.path.exists(a.out)
    try:
        with open(a.out, "a", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, COLUMNS)
            if new:
                w.writeheader()
            for k, g in enumerate(todo, 1):
                if time.time() > deadline:
                    print("süre doldu", flush=True)
                    break
                w.writerows(play(g))
                f.flush()
                os.fsync(f.fileno())  # elektrik kesilse de biten oyun diskte kalır
                if k % 200 == 0:
                    el = time.time() - start
                    print(f"{len(done) + k}/{a.games} oyun, {el / 60:.1f} dk, kalan ~{el / k * (len(todo) - k) / 60:.0f} dk", flush=True)
    except KeyboardInterrupt:
        print("Ctrl+C: durduruldu, tekrar çalıştırınca kaldığı yerden sürer", flush=True)
    finally:
        if os.name == "nt":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__ == "__main__":
    # botlar küme sırasına bağlı: hash tohumu sabit değilse aynı tohum farklı oyun verir
    if os.environ.get("PYTHONHASHSEED") != "0":
        if os.name == "nt":
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        child = subprocess.Popen([sys.executable, *sys.argv], env={**os.environ, "PYTHONHASHSEED": "0"})
        try:
            sys.exit(child.wait())
        except KeyboardInterrupt:
            sys.exit(child.wait())
    main()
