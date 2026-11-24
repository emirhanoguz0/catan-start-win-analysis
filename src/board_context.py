"""Harita bağlamı özellikleri: başlangıç yerleşimi bitince tahtanın tamamından hesaplanır (yalnız simülasyon).

python board_context.py      (src/ içinden) → data/processed/context.csv

Her oyunun yalnız başlangıç aşaması yeniden oynatılır (aynı tohum → aynı yerleşim; games.csv ile karşılaştırılarak
doğrulanır). Oyunun ilerisinden bilgi kullanılmaz: tüm özellikler 8 başlangıç köyü konduğu andaki tahtadan gelir.
Mesafe = tahtadaki köşe grafında kenar (yol) sayısı.
"""

import ctypes
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import networkx as nx
import pandas as pd

from schema import PIPS
from simulate import CODE, new_game, settlement_pairs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "data", "sim", "games.csv")
OUT = os.path.join(ROOT, "data", "processed", "context.csv")
FAR = 7  # bu mesafeden uzak limanlar "yok" sayılır
CONTEXT_COLS = ["exp_spots", "exp_best_pips", "exp_new_resources", "exp_missing_pips", "port_dist",
                "port_match_dist", "port_match_pips", "rival_near", "contested_spots", "robber_risk", "resource_share"]


def setup(game_id):
    """Başlangıç aşamasını oynatır; (oyun, harita, renk → [köy1, köy2])."""
    game, _, _, m, _ = new_game(game_id)
    while game.state.is_initial_build_phase:
        game.play_tick()
    homes = {}
    for node, (color, _) in list(game.state.board.buildings.items())[:8]:
        homes.setdefault(color, []).append(node)
    return game, m, homes


def player_context(board, m, mine, rivals):
    """Bir oyuncunun bağlam özellikleri. mine: kendi 2 köyü, rivals: rakiplerin 6 köyü."""
    g = board.buildable_subgraph
    prod = m.node_production
    pips = lambda v: round(sum(prod[v].values()) * 36)  # noqa: E731  (tam sayı: eşitlikler Dart ile aynı çözülsün)
    dist = {}
    for n in mine:
        for v, d in nx.single_source_shortest_path_length(g, n, cutoff=FAR).items():
            dist[v] = min(d, dist.get(v, FAR))
    my_pips = {}
    for n in mine:
        for r, p in prod[n].items():
            my_pips[r] = my_pips.get(r, 0) + round(p * 36)
    have = {r for r, p in my_pips.items() if p > 0}

    exp = [v for v in board.board_buildable_ids if dist.get(v, FAR) <= 2]  # 2 yolla kurulabilir boş köşeler
    new_res = set().union(*(set(prod[v]) for v in exp)) - have if exp else set()
    missing = [round(sum(p for r, p in prod[v].items() if r not in have) * 36) for v in exp]

    port_d = {r: min((dist.get(v, FAR) for v in nodes), default=FAR) for r, nodes in m.port_nodes.items()}
    # en güçlü kaynak; eşitlikte limanı yakın olan, sonra adı (Dart ile birebir aynı sonuç için kesin sıra)
    strongest = min(my_pips, key=lambda r: (-my_pips[r], port_d.get(r, FAR), r)) if my_pips else None
    two_to_one = [(d, -my_pips.get(r, 0), r) for r, d in port_d.items() if r is not None]
    near_r = min(two_to_one)[2] if two_to_one else None

    rival_d = {}
    for n in rivals:
        for v, d in nx.single_source_shortest_path_length(g, n, cutoff=2).items():
            rival_d[v] = min(d, rival_d.get(v, 2))
    rival_tiles = {t.id for n in rivals for t in m.adjacent_tiles[n]}
    my_tiles = {t.id: t for n in mine for t in m.adjacent_tiles[n]}

    board_pips = {}
    for t in m.land_tiles.values():
        if t.resource:
            board_pips[t.resource] = board_pips.get(t.resource, 0) + PIPS.get(t.number, 0)
    return {
        "exp_spots": len(exp),
        "exp_best_pips": max((pips(v) for v in exp), default=0),
        "exp_new_resources": len(new_res),
        "exp_missing_pips": max(missing, default=0),
        "port_dist": min(port_d.values(), default=FAR),
        "port_match_dist": port_d.get(strongest, FAR),
        "port_match_pips": my_pips.get(near_r, 0),
        "rival_near": sum(dist.get(n, FAR) <= 3 for n in rivals),
        "contested_spots": sum(v in rival_d for v in exp),
        # haydut, rakiplerin dokunmadığı karoya konunca yalnız beni vurur
        "robber_risk": sum(PIPS.get(t.number, 0) for i, t in my_tiles.items() if i not in rival_tiles and t.resource),
        "resource_share": max((my_pips.get(r, 0) / board_pips[r] for r in board_pips if board_pips[r]), default=0),
    }


def game_rows(game_id):
    game, m, homes = setup(game_id)
    rows = []
    for seat, color in enumerate(game.state.colors, 1):
        rivals = [n for c, ns in homes.items() if c != color for n in ns]
        row = {"game_id": f"s{game_id}", "seat": seat}
        row.update(player_context(game.state.board, m, homes[color], rivals))
        # doğrulama için: köylerin (sayı, kaynak) üçlüleri games.csv ile aynı olmalı
        row["_check"] = "|".join(f"{n}{c}" for node in homes[color] for n, c in settlement_pairs(m, node))
        rows.append(row)
    return rows


def csv_check(sim):
    cols = [f"s{s}_{k}{i}" for s in (1, 2) for i in (1, 2, 3) for k in ("n", "r")]
    return sim.game_id + "#" + sim.seat.astype(str), sim[cols].astype(str).agg(
        lambda r: "|".join(r.iloc[j] + r.iloc[j + 1] for j in range(0, 12, 2)), axis=1)


def main():
    sim = pd.read_csv(SIM, usecols=["game_id", "seat"] + [f"s{s}_{k}{i}" for s in (1, 2) for i in (1, 2, 3)
                                                          for k in ("n", "r")])
    ids = sorted({int(g[1:]) for g in sim.game_id})
    t0 = time.time()
    with Pool(max(1, os.cpu_count() - 1)) as pool:
        rows = [r for rs in pool.imap(game_rows, ids, chunksize=50) for r in rs]
    ctx = pd.DataFrame(rows)
    key, want = csv_check(sim)
    got = dict(zip(ctx.game_id + "#" + ctx.seat.astype(str), ctx._check))
    bad = sum(got.get(k) != w for k, w in zip(key, want))
    print(f"{len(ids)} oyun, {time.time() - t0:.0f} sn; games.csv ile uyuşmayan satır: {bad}", flush=True)
    if bad:
        sys.exit("yeniden oynatma games.csv ile uyuşmuyor; context.csv yazılmadı")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    ctx.drop(columns="_check").to_csv(OUT, index=False)
    print("yazıldı:", OUT)


if __name__ == "__main__":
    # simulate.py ile aynı: botlar küme sırasına bağlı, hash tohumu sabit olmalı
    if os.environ.get("PYTHONHASHSEED") != "0":
        if os.name == "nt":
            ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
        sys.exit(subprocess.call([sys.executable, *sys.argv], env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}))
    main()
