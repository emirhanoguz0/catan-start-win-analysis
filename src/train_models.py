"""Adım 3-4 — Model eğitimi, hiperparametre arama ve değerlendirme.

python train_models.py            (src/ içinden; tam koşu)
python train_models.py --quick    (küçük deneme: az veri, az deneme)
python train_models.py --baglam   (harita bağlamı özellikleri eklenir; önce board_context.py çalışmış olmalı)

Hedef: oyuncu kazandı mı (ikili sınıflandırma, taban oran %25).
- Taban kurallar (öğrenmesiz): en çok pip, en çeşitli başlangıç, hep "kaybeder".
- Modeller: lojistik regresyon, k-en yakın komşu, karar ağacı, rastgele orman, gradyan artırma, yapay sinir ağı.
- Arama: RandomizedSearchCV + GroupKFold (aynı oyunun 4 oyuncusu hep aynı katmanda), ölçüt ROC-AUC.
- Seçim: doğrulama kümesinde en yüksek ROC-AUC. Karar eşiği doğrulamada F1'i en büyük yapan değer.
- Son ölçüm: test kümesi (görülmemiş oyunlar) ve insan oyunları (dış test, ortak özellik setiyle).
Her modelin arama sonucu `models/search_<ad>.joblib` olarak saklanır; yarıda kalırsa biten modeller atlanır.
Çıktılar: models/, reports/02_model_sonuclari.md, reports/02_model_sonuclari.json, figures/2x_*.png
"""

import argparse
import json
import os
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy.stats import loguniform, randint, uniform  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,  # noqa: E402
                             f1_score, log_loss, precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GroupKFold, RandomizedSearchCV  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.tree import DecisionTreeClassifier  # noqa: E402

import preprocess as pp  # noqa: E402

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
ROOT = pp.ROOT
MODELS = os.path.join(ROOT, "models")
FIG = os.path.join(ROOT, "figures")
REPORT = os.path.join(ROOT, "reports", "02_model_sonuclari.md")
TABLE_CACHE = os.path.join(ROOT, "data", "processed", "table.pkl")
SEED = 42

# ad: (model, ölçekleme gerekir mi, arama uzayı, deneme sayısı)
SPECS = {
    "lojistik_regresyon": (LogisticRegression(max_iter=2000, class_weight="balanced"), True,
                           {"model__C": loguniform(1e-3, 1e2)}, 30),
    "k_en_yakin_komsu": (KNeighborsClassifier(), True,
                         {"model__n_neighbors": randint(25, 400), "model__weights": ["uniform", "distance"]}, 25),
    "karar_agaci": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED), False,
                    {"model__max_depth": randint(3, 16), "model__min_samples_leaf": randint(20, 500)}, 40),
    "rastgele_orman": (RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=1, random_state=SEED),
                       False, {"model__max_depth": randint(4, 20), "model__min_samples_leaf": randint(5, 200),
                               "model__max_features": uniform(0.2, 0.6)}, 40),
    "gradyan_artirma": (HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED), False,
                        {"model__learning_rate": loguniform(0.02, 0.3), "model__max_depth": randint(2, 10),
                         "model__max_leaf_nodes": randint(8, 64), "model__l2_regularization": loguniform(1e-3, 10)}, 60),
    "yapay_sinir_agi": (MLPClassifier(max_iter=300, early_stopping=True, random_state=SEED), True,
                        {"model__hidden_layer_sizes": [(32,), (64,), (64, 32), (128, 64)],
                         "model__alpha": loguniform(1e-5, 1e-1), "model__learning_rate_init": loguniform(1e-4, 1e-2)}, 25),
}
NAMES = {"lojistik_regresyon": "Lojistik regresyon", "k_en_yakin_komsu": "k-en yakın komşu",
         "karar_agaci": "Karar ağacı", "rastgele_orman": "Rastgele orman", "gradyan_artirma": "Gradyan artırma",
         "yapay_sinir_agi": "Yapay sinir ağı", "kural_en_cok_pip": "Kural: en çok pip",
         "kural_en_cesitli": "Kural: en çeşitli başlangıç", "kural_hep_kaybeder": "Kural: hep kaybeder"}


def load_table():
    newest = max(os.path.getmtime(f) for f in (pp.SIM, pp.CONTEXT_FILE) if os.path.exists(f))
    if os.path.exists(TABLE_CACHE) and os.path.getmtime(TABLE_CACHE) > newest:
        return pd.read_pickle(TABLE_CACHE)
    table = pp.make_table(pp.clean(pp.load_raw())[0])
    os.makedirs(os.path.dirname(TABLE_CACHE), exist_ok=True)
    table.to_pickle(TABLE_CACHE)
    return table


def rule_scores(df):
    """Öğrenmesiz taban kurallar: yüksek puan = kazanır."""
    return {"kural_en_cok_pip": df.pips_total.to_numpy(float),
            "kural_en_cesitli": (df.n_resources + df.pips_total / 100).to_numpy(float),
            "kural_hep_kaybeder": np.zeros(len(df))}


def best_threshold(y, score):
    p, r, t = precision_recall_curve(y, score)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    return float(t[np.argmax(f1[:-1])]) if len(t) else 0.5


def game_top1(df, score):
    """Her oyunda en yüksek puanı alan oyuncu gerçekten kazanan mı? (rastgele tahmin %25)"""
    d = pd.DataFrame({"g": df.game_id.to_numpy(), "s": score, "w": df.won.to_numpy()})
    top = d.loc[d.groupby("g").s.idxmax()]
    return float(top.w.mean())


def metrics(df, score, threshold, proba=True):
    y = df.won.to_numpy()
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    m = {"doğruluk": accuracy_score(y, pred), "hassasiyet": precision_score(y, pred, zero_division=0),
         "duyarlılık": recall_score(y, pred, zero_division=0), "özgüllük": tn / (tn + fp) if tn + fp else 0.0,
         "F1": f1_score(y, pred, zero_division=0), "oyunda_kazanani_bilme": game_top1(df, score)}
    if len(set(score)) > 1:
        m["ROC-AUC"] = roc_auc_score(y, score)
        m["PR-AUC"] = average_precision_score(y, score)
    if proba:
        m["log_kayıp"] = log_loss(y, np.clip(score, 1e-6, 1 - 1e-6))
        m["Brier"] = brier_score_loss(y, score)
    m["karmaşıklık"] = [[int(tn), int(fp)], [int(fn), int(tp)]]
    return m


def search(name, X, y, groups, quick, fresh, ctx=False, suffix=""):
    path = os.path.join(MODELS, f"search_{name}{suffix}.joblib")
    if os.path.exists(path) and not fresh:
        print(f"[{name}] önceki arama yüklendi", flush=True)
        return joblib.load(path)
    model, scale, space, n_iter = SPECS[name]
    t0 = time.time()
    rs = RandomizedSearchCV(pp.pipeline(model, full=True, scale=scale, ctx=ctx), space, n_iter=2 if quick else n_iter,
                            scoring="roc_auc", cv=GroupKFold(3 if quick else 5), n_jobs=-1, random_state=SEED,
                            refit=True)
    rs.fit(X, y, groups=groups)
    result = {"model": rs.best_estimator_, "params": rs.best_params_, "cv_auc": float(rs.best_score_),
              "cv_std": float(rs.cv_results_["std_test_score"][rs.best_index_]), "saniye": time.time() - t0}
    joblib.dump(result, path)
    print(f"[{name}] ÇD ROC-AUC {result['cv_auc']:.4f} ± {result['cv_std']:.4f}, {result['saniye'] / 60:.1f} dk", flush=True)
    return result


def table_md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for i, r in df.iterrows():
        lines.append("| " + " | ".join([str(i)] + [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r]) + " |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="küçük deneme: 4.000 eğitim satırı, 2 deneme, 3 katman")
    ap.add_argument("--fresh", action="store_true", help="kayıtlı aramaları yok say, baştan ara")
    ap.add_argument("--only", nargs="*", help="yalnız bu modeller")
    ap.add_argument("--baglam", action="store_true", help="harita bağlamı özellikleri (context.csv) eklenir")
    a = ap.parse_args(argv)
    os.makedirs(MODELS, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    t_start = time.time()

    parts = pp.split(load_table())
    train, val, test, human = parts["train"], parts["val"], parts["test"], parts["human"]
    if a.quick:
        keep = train.game_id.drop_duplicates().sample(1000, random_state=SEED)
        train = train[train.game_id.isin(keep)]
    if a.baglam and not os.path.exists(pp.CONTEXT_FILE):
        raise SystemExit("context.csv yok: önce python board_context.py")
    full, common = pp.features_of(True, a.baglam), pp.features_of(False)
    suffix = ("_baglam" if a.baglam else "") + ("_quick" if a.quick else "")
    print(f"eğitim {len(train)}, doğrulama {len(val)}, test {len(test)}, insan {len(human)} satır", flush=True)

    names = a.only or list(SPECS)
    results, rows = {}, {}
    for name in names:
        r = search(name, train[full], train.won, train.game_id, a.quick, a.fresh, a.baglam, suffix)
        score = r["model"].predict_proba(val[full])[:, 1]
        r["threshold"] = best_threshold(val.won, score)
        r["val"] = metrics(val, score, r["threshold"])
        results[name] = r
        rows[name] = r["val"]
    for name, score in rule_scores(val).items():
        th = best_threshold(val.won, score) if score.any() else 1.0
        rows[name] = metrics(val, score, th, proba=False)
        results[name] = {"threshold": th, "val": rows[name]}

    best = max(names, key=lambda n: results[n]["val"]["ROC-AUC"])
    model, th = results[best]["model"], results[best]["threshold"]
    print(f"en iyi: {best}", flush=True)

    # Son ölçüm: test (görülmemiş oyunlar) + insan oyunları
    test_score = model.predict_proba(test[full])[:, 1]
    test_m = metrics(test, test_score, th)
    test_rules = {n: metrics(test, s, results[n]["threshold"], proba=False) for n, s in rule_scores(test).items()}
    # İnsan verisinde harita yok: aynı model türü ortak özelliklerle yeniden eğitilir
    common_model = pp.pipeline(SPECS[best][0], full=False, scale=SPECS[best][1])
    common_model.set_params(**results[best]["params"])
    common_model.fit(train[common], train.won)
    c_val = common_model.predict_proba(val[common])[:, 1]
    c_th = best_threshold(val.won, c_val)
    human_score = common_model.predict_proba(human[common])[:, 1]
    human_m = metrics(human, human_score, c_th)
    human_rules = {n: metrics(human, s, results[n]["threshold"], proba=False) for n, s in rule_scores(human).items()}

    # Özellik önemi (permütasyon, doğrulama kümesi)
    imp = permutation_importance(model, val[full], val.won, scoring="roc_auc", n_repeats=3 if a.quick else 10,
                                 random_state=SEED, n_jobs=-1)
    importance = pd.Series(imp.importances_mean, index=full).sort_values(ascending=False)

    joblib.dump({"model": model, "threshold": th, "features": full}, os.path.join(MODELS, f"best_full{suffix}.joblib"))
    joblib.dump({"model": common_model, "threshold": c_th, "features": common},
                os.path.join(MODELS, f"best_common{suffix}.joblib"))

    # Grafikler
    comp = pd.DataFrame(rows).T
    comp.index = comp.index.map(NAMES)
    plt.figure(figsize=(9, 4.5))
    comp["ROC-AUC"].dropna().sort_values().plot.barh(color="#2e86c1")
    plt.axvline(0.5, ls="--", color="gray")
    plt.xlim(0.45, max(0.8, comp["ROC-AUC"].max() + 0.02))
    plt.title("Doğrulama kümesinde ROC-AUC")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"20_model_karsilastirma{suffix}.png"), dpi=150)
    plt.close("all")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name in names:
        s = results[name]["model"].predict_proba(val[full])[:, 1]
        fpr, tpr, _ = roc_curve(val.won, s)
        ax[0].plot(fpr, tpr, label=f"{NAMES[name]} ({results[name]['val']['ROC-AUC']:.3f})")
        p, r, _ = precision_recall_curve(val.won, s)
        ax[1].plot(r, p, label=NAMES[name])
    ax[0].plot([0, 1], [0, 1], "--", color="gray")
    ax[0].set(title="ROC eğrisi (doğrulama)", xlabel="yanlış pozitif oranı", ylabel="doğru pozitif oranı")
    ax[1].axhline(val.won.mean(), ls="--", color="gray")
    ax[1].set(title="Hassasiyet–duyarlılık eğrisi", xlabel="duyarlılık", ylabel="hassasiyet")
    ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"21_roc_pr{suffix}.png"), dpi=150)
    plt.close("all")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for a_, (m, ad) in zip(ax, [(test_m, "Test (bot)"), (human_m, "İnsan oyunları")]):
        sns.heatmap(np.array(m["karmaşıklık"]), annot=True, fmt="d", cmap="Blues", ax=a_, cbar=False,
                    xticklabels=["kaybeder", "kazanır"], yticklabels=["kaybetti", "kazandı"])
        a_.set(title=ad, xlabel="tahmin", ylabel="gerçek")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"22_karmasiklik{suffix}.png"), dpi=150)
    plt.close("all")
    plt.figure(figsize=(8, 6))
    importance.head(15).sort_values().plot.barh(color="#27ae60")
    plt.title(f"Özellik önemi — {NAMES[best]} (permütasyon, ROC-AUC düşüşü)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"23_ozellik_onemi{suffix}.png"), dpi=150)
    plt.close("all")
    frac = pd.DataFrame({"p": test_score, "y": test.won.to_numpy()})
    frac["bin"] = pd.cut(frac.p, np.linspace(0, 1, 11))
    cal = frac.groupby("bin", observed=True).agg(tahmin=("p", "mean"), gercek=("y", "mean"))
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.plot(cal.tahmin, cal.gercek, "o-")
    plt.title("Kalibrasyon (test)")
    plt.xlabel("tahmin edilen olasılık")
    plt.ylabel("gerçek kazanma oranı")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"24_kalibrasyon{suffix}.png"), dpi=150)
    plt.close("all")

    # Rapor
    show = ["ROC-AUC", "PR-AUC", "doğruluk", "hassasiyet", "duyarlılık", "özgüllük", "F1", "oyunda_kazanani_bilme"]
    comp_md = comp[show].sort_values("ROC-AUC", ascending=False)
    comp_md.index.name = "model"
    search_md = pd.DataFrame({NAMES[n]: {"ÇD ROC-AUC": results[n]["cv_auc"], "± std": results[n]["cv_std"],
                                         "süre (dk)": results[n]["saniye"] / 60,
                                         "en iyi parametreler": ", ".join(f"{k.split('__')[1]}={v:.4g}" if isinstance(v, float)
                                                                          else f"{k.split('__')[1]}={v}"
                                                                          for k, v in results[n]["params"].items())}
                              for n in names}).T
    search_md.index.name = "model"
    final = pd.DataFrame({"Test (bot)": test_m, "İnsan oyunları": human_m}).T[show]
    final.index.name = "küme"
    rules_test = pd.DataFrame({NAMES[n]: m for n, m in test_rules.items()}).T[["doğruluk", "F1", "oyunda_kazanani_bilme"]]
    rules_test.index.name = "test (bot)"
    rules_human = pd.DataFrame({NAMES[n]: m for n, m in human_rules.items()}).T[["doğruluk", "F1", "oyunda_kazanani_bilme"]]
    rules_human.index.name = "insan"
    imp_md = importance.head(15).to_frame("ROC-AUC düşüşü")
    imp_md.index.name = "özellik"
    lines = [
        "# 2. Model Eğitimi ve Değerlendirme" + (" — harita bağlamı eklenmiş" if a.baglam else "")
        + (" (KÜÇÜK DENEME — sonuçlar geçerli değil)" if a.quick else ""), "",
        f"Eğitim {len(train)} · doğrulama {len(val)} · test {len(test)} satır (bot oyunları, oyun bazında bölünmüş); "
        f"insan oyunları {len(human)} satır dış test. Toplam süre {(time.time() - t_start) / 60:.1f} dk.", "",
        "## Hiperparametre arama (5 katlı gruplu çapraz doğrulama, ölçüt ROC-AUC)", "", table_md(search_md), "",
        "## Doğrulama kümesinde karşılaştırma", "",
        "Eşik: her model için doğrulamada F1'i en büyük yapan değer. `oyunda_kazanani_bilme`: her oyunda en yüksek "
        "puanı alan oyuncunun gerçekten kazanma oranı (rastgele %25).", "", table_md(comp_md), "",
        "![Model karşılaştırma](../figures/20_model_karsilastirma{}.png)".format(suffix), "",
        "![ROC ve PR](../figures/21_roc_pr{}.png)".format(suffix), "",
        f"## En iyi model: {NAMES[best]}", "", f"Parametreler: `{results[best]['params']}` · eşik {th:.3f}", "",
        table_md(final), "", "Taban kurallar, test (bot):", "", table_md(rules_test), "",
        "Taban kurallar, insan oyunları:", "", table_md(rules_human), "",
        "![Karmaşıklık matrisleri](../figures/22_karmasiklik{}.png)".format(suffix), "",
        "![Kalibrasyon](../figures/24_kalibrasyon{}.png)".format(suffix), "",
        "## Hangi özellikler kazandırıyor?", "", table_md(imp_md), "",
        "![Özellik önemi](../figures/23_ozellik_onemi{}.png)".format(suffix), "",
    ]
    base_path = REPORT.replace(".md", "_quick.json" if a.quick else ".json")
    if a.baglam and os.path.exists(base_path):  # hipotez: harita bağlamı tahmini iyileştirir mi?
        with open(base_path, encoding="utf-8") as f:
            base = json.load(f)
        cmp = pd.DataFrame({NAMES[n]: {"bağlamsız": base["val"][n]["ROC-AUC"], "bağlamlı": results[n]["val"]["ROC-AUC"]}
                            for n in names if n in base["val"]}).T
        cmp["fark"] = cmp["bağlamlı"] - cmp["bağlamsız"]
        cmp.index.name = "doğrulama ROC-AUC"
        keys = ["ROC-AUC", "PR-AUC", "F1", "oyunda_kazanani_bilme"]
        tcmp = pd.DataFrame({"bağlamsız (" + NAMES[base["best"]] + ")": {k: base["test"][k] for k in keys},
                             "bağlamlı (" + NAMES[best] + ")": {k: test_m[k] for k in keys}}).T
        tcmp.index.name = "test (bot)"
        new = importance[importance.index.isin(pp.CONTEXT_NUM)].to_frame("ROC-AUC düşüşü")
        new.index.name = "bağlam özelliği"
        lines += ["## Harita bağlamı ne kazandırdı?", "",
                  "Aynı bölme, aynı modeller ve arama; tek fark 11 harita bağlamı özelliği (genişleme alanı, liman, "
                  "rakip yakınlığı). Karşılaştırma `02_model_sonuclari.json` ile.", "",
                  table_md(cmp), "", table_md(tcmp), "", table_md(new), ""]
    report = REPORT.replace(".md", f"{suffix}.md")
    with open(report, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    summary = {"best": best, "threshold": th, "val": {n: {k: v for k, v in results[n]["val"].items() if k != "karmaşıklık"}
                                                     for n in results},
               "test": test_m, "human": human_m, "importance": importance.round(5).to_dict()}
    with open(report.replace(".md", ".json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=float)
    print("rapor:", report, f"| toplam {(time.time() - t_start) / 60:.1f} dk", flush=True)


if __name__ == "__main__":
    main()
