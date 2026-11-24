"""Adım 2 — Veri analizi ve ön işleme raporu.

python eda.py        (src/ içinden)  →  figures/*.png  +  reports/01_veri_analizi.md

Soru: Catan'da başlangıç yerleşimine bakarak kazananı tahmin edebilir miyiz, en iyi başlangıç yerleri nereleri?
Veri: insan oyunları (Kaggle, Lumin, 200 satır) + bot oyunları (Catanatron, 20.000 oyun, 80.000 satır).
"""

import os
import warnings

import matplotlib

matplotlib.use("Agg")  # pencere açmadan dosyaya çizer
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from scipy import stats  # noqa: E402

import preprocess as pp  # noqa: E402
from schema import COLUMNS, DICE_COLS, END_COLS, LEAKY_COLS, PIPS, RESOURCES  # noqa: E402

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid", context="notebook")
ROOT = pp.ROOT
FIG = os.path.join(ROOT, "figures")
REPORT = os.path.join(ROOT, "reports", "01_veri_analizi.md")
KAYNAK = {"L": "Odun", "C": "Tuğla", "W": "Tahıl", "O": "Cevher", "S": "Yün"}
MOD = {"official": "Kitap kuralı", "red_rule": "Rastgele + kırmızı kural", "random": "Tamamen rastgele"}
TEORI = np.array([1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1]) / 36

rapor = []


def yaz(*parcalar):
    """Rapora metin ya da tablo ekler (tablo düz metin bloğu olarak)."""
    for p in parcalar:
        rapor.append(f"```\n{p.to_string()}\n```" if isinstance(p, (pd.DataFrame, pd.Series)) else str(p).strip())
        rapor.append("")


def kaydet(ad, aciklama):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, ad + ".png"), dpi=150, bbox_inches="tight")
    plt.close("all")
    yaz(f"![{aciklama}](../figures/{ad}.png)")


def oran_ci(g):
    p, n = g.mean(), len(g)
    h = 1.96 * np.sqrt(p * (1 - p) / n)
    return pd.Series({"kazanma": p * 100, "alt": (p - h) * 100, "üst": (p + h) * 100, "n": n})


def koy_pip(df, s):
    return sum(df[f"s{s}_n{i}"].map(PIPS).fillna(0) * df[f"s{s}_r{i}"].isin(RESOURCES) for i in (1, 2, 3))


def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    raw = pp.load_raw()
    sim = raw[raw.source == "sim"]
    yaz("# 1. Veri Analizi ve Ön İşleme", __doc__.split("\n", 2)[2])

    # 1.1 Yükleme
    yaz("## 1.1 Veri", raw.groupby("source").agg(satir=("game_id", "size"), oyun=("game_id", "nunique")))

    # 1.2 Sütun türleri
    def tur(c):
        if c in ("won", "finished", "board_red_adjacent", "end_longest_road", "end_largest_army"):
            return "ikili"
        if c in ("source", "game_id", "policy", "map_mode") or (c.startswith("s") and "_r" in c):
            return "kategorik"
        return "sayısal"

    def rol(c):
        if c == "won":
            return "hedef"
        if c in LEAKY_COLS:
            return "oyun sonu (sızıntı, modele girmez)"
        if c in ("source", "game_id", "map_seed", "game_seed", "policy", "finished"):
            return "kimlik / üst bilgi"
        return "özellik kaynağı"

    sutunlar = pd.DataFrame({"tip": [str(raw[c].dtype) for c in COLUMNS], "tür": [tur(c) for c in COLUMNS],
                             "rol": [rol(c) for c in COLUMNS],
                             "boş (insan)": raw[raw.source == "human"][COLUMNS].isna().sum().values,
                             "boş (bot)": sim[COLUMNS].isna().sum().values}, index=COLUMNS)
    kod_sut = [c for c in COLUMNS if c.startswith(("s1_r", "s2_r"))]
    kodlar = pd.DataFrame({"kod": pd.concat([raw[c] for c in kod_sut]),
                           "kaynak": pd.concat([raw["source"]] * len(kod_sut))})
    yaz("## 1.2 Sütunlar ve veri tipleri",
        "Oyun bittikten sonra bilinen sütunlar (zar sayıları, oyun sonu yapıları, puan, tur) başlangıçta kazananı "
        "tahmin eden modele verilmez: bunlar veri sızıntısı olur. Analizde kullanılırlar.",
        sutunlar.groupby(["tür", "rol"]).size().to_frame("sütun sayısı"), sutunlar,
        "Kaynak kodları: L odun, C tuğla, W tahıl, O cevher, S yün, D çöl, B deniz/boş, 3G 3:1 liman, "
        "2X X için 2:1 liman. Çöl, deniz ve limanların sayısı 0'dır.",
        pd.crosstab(kodlar.kod, kodlar.kaynak))

    # 1.3 Kopya kontrolü
    lum = pd.read_csv(os.path.join(ROOT, "data/raw/lumin/catanstats.csv"), header=None, skiprows=1, dtype=str).fillna("")
    dev = pd.read_csv(os.path.join(ROOT, "data/raw/thedevastator/my-settlers-of-catan-games-catanstats.csv"),
                      header=None, skiprows=1, dtype=str).fillna("").iloc[:, 1:]
    dev.columns = lum.columns
    dev = dev.apply(lambda s: s.str.replace(r"\.0$", "", regex=True))
    ayni = (lum.values == dev.values).all(axis=1).mean()
    tekrar = sim.drop_duplicates("game_id").duplicated(["map_seed", "game_seed"]).sum()
    yaz("## 1.3 Kopya veri kontrolü",
        f"Kaggle'daki thedevastator veri seti ile Lumin: {len(lum)} ve {len(dev)} satır, birebir aynı satır oranı "
        f"%{ayni * 100:.0f}. Kopya olduğu için kullanılmadı (aynı oyunları iki kez saymak sızıntı olurdu). "
        f"Simülasyonda tekrarlanan oyun (aynı harita + zar tohumu): {tekrar}.")

    # 1.4 Eksik değerler
    eksik = raw.groupby("source")[COLUMNS].apply(lambda d: d.isna().mean() * 100).T
    eksik = eksik[(eksik > 0).any(axis=1)]
    yaz("## 1.4 Eksik değerler",
        "Eksiklik yapısaldır: insan verisinde harita bilgisi ve oyun sonu yapıları yoktur. Lumin'deki `me` sütunu "
        "(veri sahibinin satırı) boş = 'değil' anlamındadır, 0 ile doldurulur. Eksik değer işlemeyi göstermek için "
        "ikinci bir Kaggle verisi (koftezz, 365 satır) incelendi.")
    plt.figure(figsize=(8, 5))
    sns.heatmap(eksik, annot=True, fmt=".0f", cmap="Reds", cbar_kws={"label": "% boş"})
    plt.title("Eksik değer oranı (%) — kaynağa göre")
    kaydet("01_eksik_deger", "Eksik değer oranı")
    kof = pd.read_csv(os.path.join(ROOT, "data/raw/koftezz/catan_scores.csv"))
    oran = kof.isna().mean().mul(100).sort_values(ascending=False)
    oran = oran[oran > 0]
    plt.figure(figsize=(8, 5))
    oran.plot.barh(color=["#c0392b" if v > 50 else "#e67e22" if v > 20 else "#f1c40f" for v in oran])
    plt.xlabel("% boş")
    plt.title("koftezz verisinde eksik değer oranı")
    plt.gca().invert_yaxis()
    kaydet("02_koftezz_eksik", "koftezz eksik değer")
    karar = pd.DataFrame({"boş %": oran.round(1)})
    karar["karar"] = np.where(karar["boş %"] > 50, "sütun atılır (bilgi çok az)",
                              np.where(karar["boş %"] > 20, "eksiklik göstergesi + doldurma",
                                       "ortanca / en sık değerle doldurma"))
    yaz(karar)

    # 1.5 Aykırı değerler ve tutarlılık
    oyun = sim.drop_duplicates("game_id")
    q1, q3 = oyun.turns.quantile([0.25, 0.75])
    ust = q3 + 1.5 * (q3 - q1)
    puan = (sim.end_settlements + 2 * sim.end_cities + 2 * sim.end_longest_road + 2 * sim.end_largest_army
            + sim.end_vp_cards)
    yaz("## 1.5 Aykırı değerler ve tutarlılık",
        f"- Tur sayısı: ortanca {oyun.turns.median():.0f}, IQR üst sınırı {ust:.0f}, aykırı oyun "
        f"{(oyun.turns > ust).sum()} (%{(oyun.turns > ust).mean() * 100:.1f}). Uzun oyunlar gerçek oyunlardır, "
        "çıkarılmaz ama raporlanır.\n"
        f"- Bitmeyen oyun: {(oyun.finished == 0).sum()}\n"
        f"- Oyun sonu yapılarından hesaplanan puan = kaydedilen puan: %{(puan == sim.points).mean() * 100:.1f}\n"
        f"- Her oyunda tek kazanan: %{(raw.groupby('game_id').won.sum() == 1).mean() * 100:.0f}\n"
        "- 10'dan fazla puan mümkündür (son turda birden çok puan kazanılabilir).")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    sns.boxplot(x=oyun.turns, ax=ax[0], color="#5dade2")
    ax[0].set_title("Oyun uzunluğu (tur)")
    sns.histplot(data=raw, x="points", hue="source", stat="percent", common_norm=False, discrete=True,
                 multiple="dodge", shrink=0.8, ax=ax[1])
    ax[1].set_title("Oyun sonu puanı dağılımı")
    kaydet("03_aykiri_puan", "Tur ve puan dağılımı")

    # 1.6 Zarlar
    yaz("## 1.6 Zarlar adil mi?",
        "İki zarın toplamı üçgen dağılım verir (7 en sık, %16,7). Gözlenen ile beklenen ki-kare uyum testiyle "
        "karşılaştırılır.")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for a, (kaynak, ad) in zip(ax, [("sim", "Bot oyunları (20.000)"), ("human", "İnsan oyunları (50)")]):
        d = raw[raw.source == kaynak].drop_duplicates("game_id")[DICE_COLS].sum()
        ki, p = stats.chisquare(d.values, TEORI * d.sum())
        a.bar(range(2, 13), d.values / d.sum() * 100, color="#5dade2", label="gözlenen")
        a.plot(range(2, 13), TEORI * 100, "o-", color="#c0392b", label="teorik")
        a.set_title(f"{ad}\n{d.sum():,} atış · ki-kare={ki:.1f}, p={p:.2f}")
        a.set_xticks(range(2, 13))
        a.set_xlabel("zar toplamı")
        yaz(f"- {ad}: {d.sum():,} atış, ki-kare = {ki:.1f}, p = {p:.3f}")
    ax[0].set_ylabel("%")
    ax[0].legend()
    kaydet("04_zar_dagilimi", "Zar dağılımı")
    yaz("p > 0,05 ise zarlar teoriye uyar. Tek bir oyunda ise bir sayının gelme oranı oyundan oyuna büyük oynar; bu "
        "dağılım (merkezi limit teoremi gereği) normal dağılıma yakındır.")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, sayi in zip(ax, (6, 7)):
        x = oyun[f"dice_{sayi}"] / oyun[DICE_COLS].sum(axis=1) * 100
        sns.histplot(x, bins=40, stat="density", ax=a, color="#48c9b0")
        t = np.linspace(x.min(), x.max(), 200)
        a.plot(t, stats.norm.pdf(t, x.mean(), x.std()), color="#c0392b", label="normal")
        a.axvline(TEORI[sayi - 2] * 100, ls="--", color="k", label=f"beklenen %{TEORI[sayi - 2] * 100:.1f}")
        a.set_title(f"Bir oyunda {sayi} gelme oranı (std {x.std():.1f} puan)")
        a.set_xlabel("% atış")
        a.legend()
        yaz(f"- Bir oyunda {sayi} gelme oranı: ortalama %{x.mean():.1f}, standart sapma {x.std():.1f} puan")
    kaydet("05_oyun_ici_sans", "Oyun içi şans")

    # 1.7 Sıra avantajı
    sira = raw.groupby(["source", "seat"]).won.apply(oran_ci).unstack()
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (kaynak, ad) in enumerate([("sim", "bot"), ("human", "insan")]):
        d = sira.loc[kaynak]
        ax.bar(d.index + (i - 0.5) * 0.3, d.kazanma, width=0.3, label=ad,
               yerr=[d.kazanma - d.alt, d.üst - d.kazanma], capsize=4)
    ax.axhline(25, ls="--", color="gray")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("koltuk sırası")
    ax.set_ylabel("kazanma %")
    ax.set_title("Sıraya göre kazanma oranı (%95 güven aralığı)")
    ax.legend()
    yaz("## 1.7 Sıra avantajı var mı?", sira.round(1))
    kaydet("06_sira_kazanma", "Sıraya göre kazanma")
    mod = sim.groupby(["map_mode", "seat"]).won.mean().unstack() * 100
    mod.index = mod.index.map(MOD)
    plt.figure(figsize=(7, 3.2))
    sns.heatmap(mod, annot=True, fmt=".1f", cmap="RdYlGn", center=25)
    plt.title("Kazanma % — kuruluş biçimi × koltuk sırası")
    plt.xlabel("koltuk sırası")
    plt.ylabel("")
    en_iyi = oyun.groupby("map_mode").board_best_spot.agg(["mean", "max"]).rename(index=MOD)
    yaz("### Kuruluş biçimi sıra avantajını değiştiriyor mu?",
        "Tamamen rastgele haritalarda çok iyi yerler çıktığı için ilk seçenin daha avantajlı olması beklenir.",
        mod.round(1), "Haritadaki en iyi köy yerinin pipi:", en_iyi.round(2))
    kaydet("07_kurulus_sira", "Kuruluş × sıra")

    # 1.8 Başlangıç ne kadar belirleyici
    tablo = pp.make_table(pp.clean(raw)[0])
    tablo["durum"] = tablo.won.map({1: "kazanan", 0: "kaybeden"})
    renk = {"kazanan": "#27ae60", "kaybeden": "#95a5a6"}
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, (kaynak, ad) in zip(ax, [("sim", "Bot oyunları"), ("human", "İnsan oyunları")]):
        sns.histplot(data=tablo[tablo.source == kaynak], x="pips_total", hue="durum", palette=renk, stat="percent",
                     common_norm=False, discrete=True, element="step", ax=a)
        a.set_title(f"{ad}: başlangıç pip toplamı")
        a.set_xlabel("iki köyün toplam pipi")
    yaz("## 1.8 Başlangıç ne kadar belirleyici?",
        tablo.groupby(["source", "won"])[["pips_total", "n_resources", "pips_vs_others"]].mean().round(2))
    kaydet("08_pip_kazanan", "Kazanan ve kaybedenin pipi")
    bs = tablo[tablo.source == "sim"].copy()
    bs["politika"] = bs.policy.map({"bot": "Bot (kendi seçimi)", "pips": "En çok pip kuralı"})
    ozet = bs.groupby("politika").agg(kazanma=("won", "mean"), pip=("pips_total", "mean"),
                                      cesitlilik=("n_resources", "mean"))
    ozet["kazanma"] *= 100
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, c, ad in zip(ax, ozet.columns, ["Kazanma %", "Başlangıç pipi", "Farklı kaynak sayısı"]):
        ozet[c].plot.bar(ax=a, color=["#2e86c1", "#e67e22"], rot=0)
        a.set_title(ad)
        a.set_xlabel("")
    kor = bs[["pips_total", "pips_vs_others", "n_resources", "pips_scarcity_weighted"]].corrwith(bs.won).round(3)
    yaz("### En çok pip toplamak kazandırıyor mu?",
        "Bot oyunlarında kazananlarla kaybedenlerin toplam pipi neredeyse aynı. Nedeni başlangıcı seçen kural: "
        "'en çok pip' kuralı daha çok pip topluyor ama aynı kaynağa yığılıyor ve daha az kazanıyor. Toplam pipin "
        "kazanmayla ilişkisi bu yüzden sıfıra yakın; kaynak çeşitliliği açıkça ilişkili (Simpson paradoksuna benzer).",
        ozet.round(2), "Kazanma ile korelasyon:", kor)
    kaydet("09a_pip_kurali", "Pip kuralı karşılaştırması")
    uzun = bs.melt(id_vars="won", value_vars=[f"pips_{r}" for r in RESOURCES], var_name="kaynak", value_name="pip")
    uzun["kaynak"] = uzun.kaynak.str[-1].map(KAYNAK)
    uzun["pip"] = uzun.pip.clip(upper=12)
    plt.figure(figsize=(9, 4))
    sns.lineplot(data=uzun, x="pip", y="won", hue="kaynak", estimator="mean", errorbar=None, marker="o")
    plt.gca().yaxis.set_major_formatter(lambda v, _: f"%{v * 100:.0f}")
    plt.title("Kaynak başına başlangıç pipi ve kazanma oranı (bot oyunları)")
    plt.xlabel("o kaynaktan pip (12+ birleştirildi)")
    plt.ylabel("kazanma")
    kaydet("09_kaynak_kazanma", "Kaynak başına pip ve kazanma")

    # 1.9 1. köy / 2. köy
    d = raw.assign(koy1=koy_pip(raw, 1), koy2=koy_pip(raw, 2))
    koy = d.groupby(["source", "seat"])[["koy1", "koy2"]].mean().round(2)
    koy["fark"] = koy.koy1 - koy.koy2
    fig, ax = plt.subplots(figsize=(7, 4))
    b = koy.loc["sim"]
    ax.plot(b.index, b.koy1, "o-", label="1. köy")
    ax.plot(b.index, b.koy2, "s-", label="2. köy")
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("koltuk sırası")
    ax.set_ylabel("ortalama pip")
    ax.set_title("Köy başına pip — 1. sıra ilk seçer ama 2. köyü sona kalır")
    ax.legend()
    yaz("## 1.9 Önce koymak mı, iki köyü arka arkaya koymak mı?", koy)
    kaydet("10_koy1_koy2", "1. ve 2. köy")

    # 1.10 Korelasyon
    num = [c for c in pp.FULL_NUM if c in tablo] + ["won"]
    plt.figure(figsize=(11, 9))
    sns.heatmap(bs[num].corr(), cmap="coolwarm", center=0, annot=True, fmt=".2f", annot_kws={"size": 7})
    plt.title("Korelasyon matrisi (bot oyunları)")
    yaz("## 1.10 Özellikler arası ilişki",
        "Toplam pip kaynak başına piplerle, rakibe göre fark ve sıra birbirleriyle güçlü ilişkili; doğrusal "
        "modellerde katsayı yorumunu zorlaştırır, ağaç modellerini etkilemez. Bot oyunlarında kazanmayla en ilişkili "
        "özellik kaynak çeşitliliği.")
    kaydet("11_korelasyon", "Korelasyon matrisi")

    # 1.11 İnsan / bot
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, c, ad in zip(ax[:2], ["pips_total", "n_resources"], ["Başlangıç pip toplamı", "Farklı kaynak sayısı"]):
        sns.histplot(data=tablo, x=c, hue="source", stat="percent", common_norm=False, discrete=True, ax=a,
                     element="step")
        a.set_title(ad)
    pay = tablo.groupby("source")[[f"pips_{r}" for r in RESOURCES]].sum()
    pay = pay.div(pay.sum(axis=1), axis=0).mul(100).rename(columns=lambda c: KAYNAK[c[-1]])
    pay.T.plot.bar(ax=ax[2])
    ax[2].set_title("Başlangıç pipinin kaynaklara dağılımı (%)")
    ax[2].set_ylabel("%")
    yaz("## 1.11 İnsanlar ve botlar aynı mı yerleşiyor?", pay.round(1))
    kaydet("12_insan_bot", "İnsan ve bot karşılaştırması")

    # 1.12 Kazananlar nasıl kazanıyor
    son = sim.groupby("won")[END_COLS].mean().T.round(2)
    son.columns = ["kaybeden", "kazanan"]
    yaz("## 1.12 Kazananlar nasıl kazanıyor? (bot oyunları)", son)

    # 1.13 Ön işleme hattı
    temiz, rap = pp.clean(raw)
    parcalar = pp.split(pp.make_table(temiz))
    boyut = pd.DataFrame({k: {"satır": len(v), "oyun": v.game_id.nunique(), "kazanan %": round(v.won.mean() * 100, 1)}
                          for k, v in parcalar.items()}).T
    hat = pp.preprocessor(full=True).fit(parcalar["train"][pp.features_of(True)])
    X = hat.transform(parcalar["train"][pp.features_of(True)])
    yaz("## 1.13 Ön işleme hattı",
        "1. Temizlik: bitmeyen, oyuncusu eksik ve kazananı tek olmayan oyunlar çıkarılır.\n"
        "2. Özellik çıkarımı: sayı → pip (6 ve 8 = 5, 2 ve 12 = 1), kaynak başına pip, çeşitlilik, liman, rakibe göre fark.\n"
        "3. Sızıntı ayıklama: zar sayıları, oyun sonu yapıları, puan ve tur modele verilmez.\n"
        "4. Bölme: simülasyon oyun bazında %70 eğitim, %15 doğrulama, %15 test; insan verisi dış test.\n"
        "5. Hat (yalnız eğitimde öğrenilir): ortanca ile doldurma + eksiklik göstergesi + ölçekleme; koltuk ve kuruluş "
        "biçimi için one-hot.",
        pd.Series(rap), boyut, f"Eğitim matrisi: {X.shape}",
        "Hat çıkışındaki sütunlar: " + ", ".join(hat.get_feature_names_out()))

    with open(REPORT, "w", encoding="utf-8") as f:
        f.write("\n".join(rapor))
    print("rapor:", REPORT)
    print("grafikler:", FIG)


if __name__ == "__main__":
    main()
