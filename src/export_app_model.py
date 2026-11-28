"""Hexpert uygulama modeli: bot + insan oyunları tek veri seti, gradyan artırma, JSON'a dışa aktarma.

python export_app_model.py      (src/ içinden; önce board_context.py)

- Girdiler: tam özellik seti + harita bağlamı; `map_mode` yok (fotoğraftan bilinemez), koltuk sayısal.
- Ön işleme yok: HistGradientBoosting eksik değeri kendisi yönetir (insan satırlarında harita sütunları boş),
  böylece telefonda (Dart) yalnız ağaç gezmek yeter.
- Hiperparametre: `--baglam` aramasındaki en iyi gradyan artırma ayarları.
Çıktılar: models/app_model.joblib, docs/app_model.json, tests/fixtures/parity_games.json, reports/03_uygulama_modeli.md
"""

import json
import math
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier

import preprocess as pp
import train_models as tm

FEATURES = [f for f in pp.FULL_NUM + pp.CONTEXT_NUM] + ["seat"]
OUT_JSON = os.path.join(pp.ROOT, "docs", "app_model.json")  # web sitesi (GitHub Pages) ve Hexpert bunu kullanır
PARITY = os.path.join(pp.ROOT, "tests", "fixtures", "parity_games.json")
REPORT = os.path.join(pp.ROOT, "reports", "03_uygulama_modeli.md")
HEXPERT_VALIDATION = os.path.join(pp.ROOT, "..", "Hexpert", "validation")


def export_trees(model):
    """sklearn'ün iç ağaç yapısı → sade JSON. Tahmin: sigmoid(taban + Σ yaprak değerleri)."""
    trees = []
    for (pred,) in model._predictors:
        n = pred.nodes
        trees.append({"f": n["feature_idx"].tolist(), "t": [float(x) for x in n["num_threshold"]],
                      "m": n["missing_go_to_left"].astype(int).tolist(), "l": n["left"].tolist(),
                      "r": n["right"].tolist(), "v": [float(x) for x in n["value"]],
                      "leaf": n["is_leaf"].astype(int).tolist()})
    return {"features": FEATURES, "baseline": float(np.ravel(model._baseline_prediction)[0]), "trees": trees}


def predict_json(m, x):
    """Dart'taki gezginin Python eşi (dışa aktarmanın doğruluğunu sınar)."""
    raw = m["baseline"]
    for t in m["trees"]:
        i = 0
        while not t["leaf"][i]:
            v = x[t["f"][i]]
            left = t["m"][i] if v is None or (isinstance(v, float) and math.isnan(v)) else v <= t["t"][i]
            i = t["l"][i] if left else t["r"][i]
        raw += t["v"][i]
    return 1 / (1 + math.exp(-raw))


def parity_games(test, model, n=200):
    """Test oyunlarından n tanesi Hexpert board JSON'una çevrilir; beklenen özellik ve olasılıklarla."""
    sys.path.insert(0, os.path.abspath(HEXPERT_VALIDATION))
    from mapping import to_hexpert
    from board_context import setup
    games = []
    sim = test[test.source == "sim"]
    for gid in sorted(sim.game_id.unique(), key=lambda g: int(g[1:]))[:n]:
        game, m, homes = setup(int(gid[1:]))
        placed = [(node, seat, "settlement") for seat, color in enumerate(game.state.colors, 1) for node in homes[color]]
        req = to_hexpert(m, {"playerCount": 4, "myPosition": 1}, placed)
        rows = sim[sim.game_id == gid].sort_values("seat")
        x = rows[FEATURES]
        req["expected"] = [{"seat": int(s), "features": {k: float(v) for k, v in zip(FEATURES, r)},
                            "proba": float(p)} for s, r, p in zip(rows.seat, x.to_numpy(float),
                                                                   model.predict_proba(x)[:, 1])]
        games.append(req)
    return games


def main():
    table = tm.load_table()
    parts = pp.split(table, mixed=True)
    train, val, test = parts["train"], parts["val"], parts["test"]
    params = joblib.load(os.path.join(tm.MODELS, "search_gradyan_artirma_baglam.joblib"))["params"]
    model = HistGradientBoostingClassifier(class_weight="balanced", random_state=tm.SEED)
    model.set_params(**{k.split("__")[1]: v for k, v in params.items()})
    model.fit(train[FEATURES], train.won)
    th = tm.best_threshold(val.won, model.predict_proba(val[FEATURES])[:, 1])

    rows = {}
    for name, part in [("Test (tümü)", test), ("Test — bot", test[test.source == "sim"]),
                       ("Test — insan", test[test.source == "human"])]:
        rows[name] = tm.metrics(part, model.predict_proba(part[FEATURES])[:, 1], th)
    rng = np.random.default_rng(tm.SEED)  # insan alt kümesi küçük: oyun bazında bootstrap güven aralığı
    hum = test[test.source == "human"]
    hp = model.predict_proba(hum[FEATURES])[:, 1]
    gids = hum.game_id.unique()
    boots = []
    for _ in range(2000):
        pick = rng.choice(gids, len(gids))
        idx = np.concatenate([np.flatnonzero(hum.game_id.to_numpy() == g) for g in pick])
        if hum.won.to_numpy()[idx].std() > 0:
            boots.append(tm.roc_auc_score(hum.won.to_numpy()[idx], hp[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    exported = export_trees(model)
    exported["threshold"] = th
    sample = pd.concat([test[FEATURES].head(500), hum[FEATURES]])  # insan satırları: eksik değer yolu da sınanır
    diff = max(abs(predict_json(exported, list(r)) - p)
               for r, p in zip(sample.to_numpy(float), model.predict_proba(sample)[:, 1]))
    assert diff < 1e-9, f"JSON dışa aktarma sklearn'den sapıyor: {diff}"
    joblib.dump({"model": model, "threshold": th, "features": FEATURES}, os.path.join(tm.MODELS, "app_model.joblib"))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(exported, f, separators=(",", ":"))
    with open(PARITY, "w", encoding="utf-8") as f:
        json.dump(parity_games(test, model), f, separators=(",", ":"))

    show = ["ROC-AUC", "PR-AUC", "doğruluk", "F1", "oyunda_kazanani_bilme"]
    res = pd.DataFrame(rows).T[show]
    res.index.name = "küme"
    n_h = {k: (v.source == "human").sum() for k, v in parts.items()}
    lines = ["# 3. Uygulama modeli (Hexpert)", "",
             "Bot ve insan oyunları **tek veri seti**; ikisi de oyun bazında %70/15/15 bölündü "
             f"(insan satırı: eğitim {n_h['train']}, doğrulama {n_h['val']}, test {n_h['test']}). "
             f"Model: gradyan artırma, {len(FEATURES)} girdi (harita bağlamı dahil, `map_mode` hariç), "
             f"{len(exported['trees'])} ağaç, eşik {th:.3f}.", "",
             tm.table_md(res), "",
             f"İnsan test alt kümesinde ROC-AUC %95 güven aralığı (oyun bazında bootstrap): [{lo:.2f}, {hi:.2f}] — "
             f"{len(gids)} oyun; sonuç yalnız yön gösterir.", "",
             f"Telefona ve web sitesine giden dosya: `docs/app_model.json` ({os.path.getsize(OUT_JSON) / 1024:.0f} KB). "
             f"JSON gezgini ile sklearn arasındaki en büyük fark: {diff:.1e}.", ""]
    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":  # eşitlik verisi için başlangıç yeniden oynatılıyor
        import subprocess
        sys.exit(subprocess.call([sys.executable, *sys.argv], env={**os.environ, "PYTHONHASHSEED": "0", "PYTHONUTF8": "1"}))
    main()
