"""Başlangıç yerleşiminden özellikler. Yalnız oyun başında bilinen bilgi kullanılır (sızıntı yok)."""

import numpy as np
import pandas as pd

from schema import PIPS, RESOURCES


def _pairs(row, s):
    return [(int(row[f"s{s}_n{i}"]), str(row[f"s{s}_r{i}"])) for i in (1, 2, 3)]


def player_features(row):
    pips = dict.fromkeys(RESOURCES, 0)
    numbers, ports = set(), set()
    n68 = desert = sea = 0
    for s in (1, 2):
        for number, code in _pairs(row, s):
            if code in RESOURCES:
                pips[code] += PIPS.get(number, 0)
                numbers.add(number)
                n68 += number in (6, 8)
            elif code == "D":
                desert += 1
            elif code == "B":
                sea += 1
            else:
                ports.add(code)
    f = {f"pips_{r}": pips[r] for r in RESOURCES}
    f["pips_total"] = sum(pips.values())
    f["n_resources"] = sum(v > 0 for v in pips.values())
    f["n_numbers"] = len(numbers)
    f["n_6_8"] = n68
    f["desert_adjacent"] = desert
    f["sea_adjacent"] = sea
    f["port_3to1"] = int("3G" in ports)
    f["port_2to1"] = int(any(p.startswith("2") for p in ports))
    f["port_2to1_match"] = int(any(p.startswith("2") and pips.get(p[1], 0) > 0 for p in ports))
    return f


def build_features(df):
    """Satır başına özellikler + aynı oyundaki rakiplere göre göreli özellikler."""
    feats = pd.DataFrame([player_features(r) for _, r in df.iterrows()], index=df.index)
    out = pd.concat([df[["source", "game_id", "seat", "won", "points"]], feats], axis=1)
    g = out.groupby("game_id")["pips_total"]
    out["pips_vs_others"] = out["pips_total"] - (g.transform("sum") - out["pips_total"]) / (g.transform("count") - 1)
    out["pips_rank"] = g.rank(ascending=False, method="min").astype(int)
    if "board_pips_L" in df:  # haritadaki kıtlığa göre ağırlık: az bulunan kaynağın pipi daha değerli
        board = df[[f"board_pips_{r}" for r in RESOURCES]].to_numpy(float)
        mean = board.mean(axis=1, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            weights = np.where(board > 0, mean / board, np.nan)
        own = out[[f"pips_{r}" for r in RESOURCES]].to_numpy(float)
        out["pips_scarcity_weighted"] = np.nansum(own * weights, axis=1)
        out.loc[np.isnan(board).any(axis=1), "pips_scarcity_weighted"] = np.nan  # insan verisinde harita yok
    return out
