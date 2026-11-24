"""Ön işleme: ham veri → temizlenmiş özellik tablosu → eğitim/doğrulama/test bölmesi → scikit-learn hattı.

Ölçekleme, doldurma ve one-hot yalnız eğitim verisinde öğrenilir (hat içinde); doğrulama ve teste sızmaz.
"""

import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import build_features
from parse_lumin import load_lumin
from schema import COLUMNS, LEAKY_COLS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SIM = os.path.join(ROOT, "data", "sim", "games.csv")
LUMIN = os.path.join(ROOT, "data", "raw", "lumin", "catanstats.csv")

# Her iki kaynakta da hesaplanabilen özellikler (insan verisinde harita yok).
COMMON_NUM = ["pips_L", "pips_C", "pips_W", "pips_O", "pips_S", "pips_total", "n_resources", "n_numbers", "n_6_8",
              "desert_adjacent", "sea_adjacent", "port_3to1", "port_2to1", "port_2to1_match", "pips_vs_others",
              "pips_rank"]
COMMON_CAT = ["seat"]
# Yalnız simülasyonda olan harita bilgisi: tam özellik seti.
FULL_NUM = COMMON_NUM + ["pips_scarcity_weighted", "board_best_spot", "board_red_adjacent"]
FULL_CAT = COMMON_CAT + ["map_mode"]
# Harita bağlamı (board_context.py): genişleme alanı, liman, rakip yakınlığı. Yalnız simülasyon.
CONTEXT_FILE = os.path.join(ROOT, "data", "processed", "context.csv")
CONTEXT_NUM = ["exp_spots", "exp_best_pips", "exp_new_resources", "exp_missing_pips", "port_dist",
               "port_match_dist", "port_match_pips", "rival_near", "contested_spots", "robber_risk", "resource_share"]
TARGET = "won"


def load_raw(sim=SIM, lumin=LUMIN):
    """İki kaynak ortak şemada, tek tabloda."""
    frames = [load_lumin(lumin)]
    if os.path.exists(sim):
        frames.append(pd.read_csv(sim))
    return pd.concat(frames, ignore_index=True).reindex(columns=COLUMNS)


def clean(raw):
    """Bitmeyen oyunlar ve 4 oyuncusu tamamlanmamış oyunlar çıkarılır; neyin çıkarıldığı raporlanır."""
    report = {"başlangıç": len(raw)}
    df = raw[raw["finished"] == 1]
    report["bitmeyen oyun satırı"] = len(raw) - len(df)
    sizes = df.groupby("game_id")["seat"].transform("count")
    report["eksik oyuncu satırı"] = int((sizes != 4).sum())
    df = df[sizes == 4]
    winners = df.groupby("game_id")["won"].transform("sum")
    report["kazananı tek olmayan oyun satırı"] = int((winners != 1).sum())
    df = df[winners == 1]
    report["kalan"] = len(df)
    return df.reset_index(drop=True), report


def make_table(df):
    """Özellikler + hedef + analiz sütunları. Sızıntılı sütunlar modele verilmez ama analiz için tabloda kalır."""
    feats = build_features(df)
    extra = df[["map_mode", "policy", "board_best_spot", "board_red_adjacent"] + LEAKY_COLS].drop(columns="points")
    table = pd.concat([feats, extra], axis=1)
    if os.path.exists(CONTEXT_FILE):  # insan satırlarında harita yok → NaN
        table = table.merge(pd.read_csv(CONTEXT_FILE), on=["game_id", "seat"], how="left", validate="one_to_one")
    return table


def split(table, test=0.15, val=0.15, seed=42, mixed=False):
    """Simülasyon oyun bazında eğitim/doğrulama/test; insan verisi ayrı dış test. Aynı oyunun 4 oyuncusu ayrılmaz.
    mixed=True: bot ve insan oyunları tek veri seti; ikisi de oyun bazında aynı oranlarla bölünür."""
    if mixed:
        a = split(table[table["source"] == "sim"], test, val, seed)
        b = split(table[table["source"] == "human"].assign(source="sim"), test, val, seed)
        return {k: pd.concat([a[k], b[k].assign(source="human")]) for k in ("train", "val", "test")}
    sim, human = table[table["source"] == "sim"], table[table["source"] == "human"]
    rest_idx, test_idx = next(GroupShuffleSplit(1, test_size=test, random_state=seed).split(sim, groups=sim["game_id"]))
    rest = sim.iloc[rest_idx]
    tr_idx, va_idx = next(GroupShuffleSplit(1, test_size=val / (1 - test), random_state=seed)
                          .split(rest, groups=rest["game_id"]))
    return {"train": rest.iloc[tr_idx], "val": rest.iloc[va_idx], "test": sim.iloc[test_idx], "human": human}


def preprocessor(full=False, scale=True, ctx=False):
    """Sayısallar: eksikse ortanca + eksiklik göstergesi, isteğe bağlı ölçekleme. Kategorikler: one-hot."""
    num, cat = (FULL_NUM, FULL_CAT) if full else (COMMON_NUM, COMMON_CAT)
    num = num + (CONTEXT_NUM if ctx else [])
    steps = [SimpleImputer(strategy="median", add_indicator=True)] + ([StandardScaler()] if scale else [])
    return ColumnTransformer([
        ("sayisal", make_pipeline(*steps), num),
        ("kategorik", OneHotEncoder(handle_unknown="ignore"), cat),
    ])


def pipeline(model, full=False, scale=True, ctx=False):
    return Pipeline([("onisleme", preprocessor(full, scale, ctx)), ("model", model)])


def features_of(full=False, ctx=False):
    return (FULL_NUM + (CONTEXT_NUM if ctx else []) + FULL_CAT) if full else (COMMON_NUM + COMMON_CAT)
