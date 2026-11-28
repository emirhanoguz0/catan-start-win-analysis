"""Web uygulaması için kazanma tahmini: Hexpert harita JSON'u -> 31 girdi -> olasılık.

Hexpert `lib/core/win_features.dart` ve `win_model.dart`'ın birebir Python eşi (o da `features.py` +
`board_context.py` ile birebir). Eşitlik testi: tests/test_web.py (tests/fixtures/parity_games.json, 200 oyun).
Catanatron ve sklearn gerekmez; yalnız standart kütüphane.

Harita JSON'u: {"tiles": [{"q","r","terrain","number"}], "ports": [{"q","r","side","kind"}],
"placed": [{"node": [[q,r],[q,r],[q,r]], "player": 1..4}]}. Koordinatlar eksenel, köşe = üç hex.
"""

import json
import math
import os

FAR = 7  # bu mesafeden uzak liman/köşe "yok" sayılır
DIRS = [(1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1)]
CODES = ["L", "C", "W", "O", "S"]  # Dart _code sırası (pips_* ve kıtlık toplamı bu sırayla)
TERRAIN_CODE = {"forest": "L", "hills": "C", "fields": "W", "mountains": "O", "pasture": "S"}
CATAN_NAME = {"L": "WOOD", "C": "BRICK", "W": "WHEAT", "O": "ORE", "S": "SHEEP"}
PORT_CODE = {"wood": "L", "brick": "C", "grain": "W", "ore": "O", "wool": "S", "any3": None}
TERRAINS = set(TERRAIN_CODE) | {"desert", "sea"}
MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "app_model.json")


class BoardError(ValueError):
    """Kullanıcıya gösterilecek Türkçe hata."""


def pips(number):
    return 6 - abs(7 - number) if number and 2 <= number <= 12 and number != 7 else 0


def neighbors(h):
    return [(h[0] + dq, h[1] + dr) for dq, dr in DIRS]


def node_key(hexes):
    return tuple(sorted(tuple(h) for h in hexes))


def nodes_of_hex(h):
    n = neighbors(h)
    return [node_key((h, n[i], n[(i + 1) % 6])) for i in range(6)]


def adjacent_nodes(node):
    a, b, c = node

    def other(x, y, notc):
        return next(h for h in neighbors(x) if h != notc and h in neighbors(y))
    return [node_key((a, b, other(a, b, c))), node_key((a, c, other(a, c, b))), node_key((b, c, other(b, c, a)))]


def side_nodes(h, side):
    n = nodes_of_hex(h)
    return n[(side + 5) % 6], n[side]


class Ctx:
    def __init__(self, tiles, ports):
        self.tiles = tiles  # {(q, r): (terrain, number)}
        self.land_nodes = {n for h, (t, _) in tiles.items() if t != "sea" for n in nodes_of_hex(h)}
        self.ports_at, self.port_nodes = {}, {}
        for q, r, side, kind in ports:
            for n in side_nodes((q, r), side):
                at = self.ports_at.setdefault(n, [])
                if kind not in at:
                    at.append(kind)
                self.port_nodes.setdefault(kind, set()).add(n)
        self.board_pips = {}
        for t, num in tiles.values():
            code = TERRAIN_CODE.get(t)
            if code:
                self.board_pips[code] = self.board_pips.get(code, 0) + pips(num)

    def land(self, h):
        return h in self.tiles and self.tiles[h][0] != "sea"

    def land_tiles(self, n):
        return [self.tiles[h] for h in n if self.land(h)]

    def production(self, n):
        out = {}
        for t, num in self.land_tiles(n):
            code = TERRAIN_CODE.get(t)
            if code:
                out[code] = out.get(code, 0) + pips(num)
        return out

    def node_pips(self, n):
        return sum(self.production(n).values())

    def distances(self, start, cutoff):
        out = {}
        for s in start:
            dist, frontier = {s: 0}, [s]
            for step in range(1, cutoff + 1):
                nxt = []
                for n in frontier:
                    for m in adjacent_nodes(n):
                        if m in dist or not (n in self.land_nodes and m in self.land_nodes):
                            continue
                        dist[m] = step
                        nxt.append(m)
                frontier = nxt
                if not frontier:
                    break
            for n, d in dist.items():
                if d < out.get(n, cutoff + 1):
                    out[n] = d
        return out


def pairs(c, n):
    out = [(num or 0, TERRAIN_CODE.get(t, "D")) for t, num in c.land_tiles(n)]
    for kind in c.ports_at.get(n, []):
        if len(out) < 3:
            out.append((0, "3G" if kind == "any3" else "2" + PORT_CODE[kind]))
    out += [(0, "B")] * (3 - len(out))
    return out[:3]


def player_features(c, homes):
    p = {r: 0 for r in CODES}
    numbers, ports = set(), set()
    n68 = desert = sea = 0
    for n in homes:
        for number, code in pairs(c, n):
            if code in p:
                p[code] += pips(number)
                numbers.add(number)
                n68 += number in (6, 8)
            elif code == "D":
                desert += 1
            elif code == "B":
                sea += 1
            else:
                ports.add(code)
    f = {f"pips_{r}": float(p[r]) for r in CODES}
    f.update({
        "pips_total": float(sum(p.values())),
        "n_resources": float(sum(v > 0 for v in p.values())),
        "n_numbers": float(len(numbers)),
        "n_6_8": float(n68),
        "desert_adjacent": float(desert),
        "sea_adjacent": float(sea),
        "port_3to1": float("3G" in ports),
        "port_2to1": float(any(s.startswith("2") for s in ports)),
        "port_2to1_match": float(any(s.startswith("2") and p[s[1:]] > 0 for s in ports)),
    })
    return f


def context(c, mine, rivals, occupied):
    dist = c.distances(mine, FAR)

    def d(n):
        return dist.get(n, FAR)
    my_pips = {}
    for n in mine:
        for r, v in c.production(n).items():
            my_pips[r] = my_pips.get(r, 0) + v
    have = {r for r, v in my_pips.items() if v > 0}

    free = [n for n in c.land_nodes if n not in occupied and not any(m in occupied for m in adjacent_nodes(n))]
    exp = [n for n in free if d(n) <= 2]
    new_res = {r for n in exp for r in c.production(n)} - have
    missing = [sum(v for r, v in c.production(n).items() if r not in have) for n in exp]

    port_d = {k: min([FAR] + [d(n) for n in ns]) for k, ns in c.port_nodes.items()}

    def port_dist_of(r):
        kind = "any3" if r is None else next(k for k, v in PORT_CODE.items() if v == r)
        return port_d.get(kind, FAR)
    strongest = min(my_pips, key=lambda r: (-my_pips[r], port_dist_of(r), CATAN_NAME[r]), default=None)
    near = [(dd, -my_pips.get(PORT_CODE[k], 0), CATAN_NAME[PORT_CODE[k]], PORT_CODE[k])
            for k, dd in port_d.items() if PORT_CODE[k]]
    near_r = min(near)[3] if near else None

    rival_d = c.distances(rivals, 2)
    rival_tiles = {h for n in rivals for h in n if c.land(h)}
    my_tiles = {h for n in mine for h in n if c.land(h)}
    share = max([0.0] + [my_pips.get(r, 0) / v for r, v in c.board_pips.items() if v])
    return {
        "exp_spots": float(len(exp)),
        "exp_best_pips": float(max([0] + [c.node_pips(n) for n in exp])),
        "exp_new_resources": float(len(new_res)),
        "exp_missing_pips": float(max([0] + missing)),
        "port_dist": float(min([FAR] + list(port_d.values()))),
        "port_match_dist": float(port_dist_of(strongest)),
        "port_match_pips": float(my_pips.get(near_r, 0) if near_r else 0),
        "rival_near": float(sum(d(n) <= 3 for n in rivals)),
        "contested_spots": float(sum(n in rival_d for n in exp)),
        "robber_risk": float(sum(pips(c.tiles[h][1]) for h in my_tiles
                                 if h not in rival_tiles and TERRAIN_CODE.get(c.tiles[h][0]))),
        "resource_share": share,
    }


def red_adjacent(tiles):
    red = {h for h, (t, num) in tiles.items() if t != "sea" and num in (6, 8)}
    return any(n in red for h in red for n in neighbors(h))


def parse(req):
    """İstek JSON'u -> (tiles, ports, placed); bozuk girdi BoardError."""
    try:
        tiles = {}
        for t in req["tiles"]:
            if t["terrain"] not in TERRAINS:
                raise BoardError(f"bilinmeyen arazi: {t['terrain']}")
            tiles[(int(t["q"]), int(t["r"]))] = (t["terrain"], None if t.get("number") is None else int(t["number"]))
        ports = [(int(p["q"]), int(p["r"]), int(p["side"]), p["kind"]) for p in req.get("ports", [])]
        placed = [(node_key(p["node"]), int(p["player"])) for p in req.get("placed", [])]
    except (KeyError, TypeError, ValueError) as e:
        if isinstance(e, BoardError):
            raise
        raise BoardError("harita verisi okunamadı") from e
    if any(k not in PORT_CODE or side not in range(6) for _, _, side, k in ports):
        raise BoardError("geçersiz liman")
    return tiles, ports, placed


def validate(tiles, ports, placed):
    land = [h for h, (t, _) in tiles.items() if t != "sea"]
    if not land:
        raise BoardError("haritada kara karosu yok")
    for h, (t, num) in tiles.items():
        if t in TERRAIN_CODE and not pips(num):
            raise BoardError(f"{t} karosunun sayısı eksik ({h[0]},{h[1]})")
    c = Ctx(tiles, [])
    for q, r, side, _ in ports:
        if tiles.get((q, r), ("", None))[0] != "sea" or not c.land(neighbors((q, r))[side]):
            raise BoardError("liman denizde ve karaya bakan kenarda olmalı")
    nodes = [n for n, _ in placed]
    land_nodes = c.land_nodes
    if any(n not in land_nodes for n in nodes):
        raise BoardError("köy kara köşesinde olmalı")
    if len(set(nodes)) != len(nodes):
        raise BoardError("aynı köşeye iki köy konamaz")
    if any(m in nodes for n in nodes for m in adjacent_nodes(n)):
        raise BoardError("iki köy yan yana olamaz (uzaklık kuralı)")
    counts = {p: 0 for p in range(1, 5)}
    for _, p in placed:
        if p not in counts:
            raise BoardError("oyuncu 1-4 olmalı")
        counts[p] += 1
    if any(v != 2 for v in counts.values()):
        raise BoardError("4 oyuncunun her biri 2 köy koymalı")


def win_features(tiles, ports, placed):
    """{oyuncu: {girdi: değer}}; 4 oyuncu × 2 köy değilse None (Dart winFeatures)."""
    homes = {}
    for n, p in placed:
        homes.setdefault(p, []).append(n)
    if len(homes) != 4 or any(len(h) != 2 for h in homes.values()):
        return None
    c = Ctx(tiles, ports)
    occupied = {n for n, _ in placed}
    out = {p: player_features(c, h) for p, h in homes.items()}
    totals = {p: f["pips_total"] for p, f in out.items()}
    total = sum(totals.values())
    bp = [float(c.board_pips.get(r, 0)) for r in CODES]
    mean = sum(bp) / len(bp)
    best = float(max([0] + [c.node_pips(n) for n in c.land_nodes]))
    red = 1.0 if red_adjacent(tiles) else 0.0
    for me, f in out.items():
        f["pips_vs_others"] = totals[me] - (total - totals[me]) / 3
        f["pips_rank"] = float(1 + sum(v > totals[me] for v in totals.values()))
        w = 0.0
        for i, r in enumerate(CODES):
            if bp[i] > 0:
                w += f[f"pips_{r}"] * (mean / bp[i])
        f["pips_scarcity_weighted"] = w
        f["board_best_spot"] = best
        f["board_red_adjacent"] = red
        rivals = [n for o, h in homes.items() if o != me for n in h]
        f.update(context(c, homes[me], rivals, occupied))
        f["seat"] = float(me)
    return out


def load_model(path=MODEL_PATH):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def probability(model, feats):
    """Ağaç gezgini (export_app_model.predict_json ve Dart WinModel ile aynı)."""
    x = [feats.get(name, math.nan) for name in model["features"]]
    raw = model["baseline"]
    for t in model["trees"]:
        i = 0
        while not t["leaf"][i]:
            v = x[t["f"][i]]
            left = t["m"][i] if math.isnan(v) else v <= t["t"][i]
            i = t["l"][i] if left else t["r"][i]
        raw += t["v"][i]
    return 1 / (1 + math.exp(-raw))


def predict(model, req):
    """İstek -> 4 oyuncunun olasılığı ve payı (uygulamadaki kart gibi toplam 1'e ölçeklenir)."""
    tiles, ports, placed = parse(req)
    validate(tiles, ports, placed)
    feats = win_features(tiles, ports, placed)
    probs = {p: probability(model, f) for p, f in feats.items()}
    total = sum(probs.values())
    return [{"player": p, "probability": probs[p], "share": probs[p] / total, "features": feats[p]}
            for p in sorted(probs)]
