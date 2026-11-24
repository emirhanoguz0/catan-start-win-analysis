"""Kaggle "My Settlers of Catan Games" (Lumin, CC BY-NC-SA 4.0) → ortak şema.

Ham dosyada köy sütunları başlıksızdır (settlement1 + 5 boş başlık). Oyun sonu sütunları (zar dağılımı,
üretim, takas) başlangıçta bilinmediği için ortak şemaya alınmaz; ayrı analiz için `load_lumin_full` kullanılır.
"""

import pandas as pd

from schema import COLUMNS, SETTLEMENT_COLS

DICE = [str(n) for n in range(2, 13)]
POSTGAME = ["production", "tradeGain", "robberCardsGain", "totalGain", "tradeLoss", "robberCardsLoss",
            "tribute", "totalLoss", "totalAvailable"]


def load_lumin_full(path):
    """Tüm sütunlar, anlamlı adlarla; tipler düzeltilmiş, `me` boşları 0."""
    raw = pd.read_csv(path, header=None, skiprows=1, dtype=str)
    names = ["gameNum", "player", "points", "me"] + [f"dice_{d}" for d in DICE] + SETTLEMENT_COLS + POSTGAME
    raw.columns = names
    for c in names:
        if c not in SETTLEMENT_COLS or c.split("_")[1].startswith("n"):
            raw[c] = pd.to_numeric(raw[c], errors="raise") if c != "me" else pd.to_numeric(raw[c]).fillna(0)
    raw["me"] = raw["me"].astype(int)
    return raw


def load_lumin(path):
    """Ortak şemaya çevrilmiş insan verisi."""
    full = load_lumin_full(path)
    df = pd.DataFrame({
        "source": "human",
        "game_id": "h" + full["gameNum"].astype(str),
        "seat": full["player"].astype(int),
        "points": full["points"].astype(int),
        "won": (full["points"] >= 10).astype(int),
        "finished": 1,
    })
    for c in SETTLEMENT_COLS:
        df[c] = full[c]
    for d in DICE:
        df[f"dice_{d}"] = full[f"dice_{d}"]
    return df.reindex(columns=COLUMNS)
