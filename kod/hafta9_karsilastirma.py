"""
Hafta 9 - Üç modelin AYNI test blokları üzerinde son karşılaştırması.

Girdi : hafta9_if_pca.py ve hafta9_deeplog.py çıktıları (cikti/ klasörü)
Çıktı :
  son_tablo.csv        : her model için 5 tekrarın test P, R, F1 ortalaması ± örnek std. sapması
  mcnemar.csv          : her tohumda model çiftleri için McNemar testi (aynı test blokları)
  tamamlayicilik.csv   : tohum 0'da test anomalilerinin hangi modelce yakalandığı
  sayim_ayni_bloklar.txt : sayım vektörü bir normal bloğunkiyle aynı olan anomalilerde yakalama
  birlesik.csv         : (keşif amaçlı) PCA VEYA DeepLog-belirteçli birleşik kural
Kullanım: python hafta9_karsilastirma.py --veri ../veri --cikti ../cikti
"""
import argparse
import numpy as np, pandas as pd
from scipy.stats import binomtest, chi2
from ortak import veri_yukle, bol, sayim_matrisi, olc, TOHUMLAR

MODELLER = {"Isolation Forest": "IF", "PCA": "PCA",
            "DeepLog belirteçsiz": "DeepLog_temel", "DeepLog belirteçli": "DeepLog_belirtecli"}
CIFTLER = [("PCA", "DeepLog belirteçli"), ("Isolation Forest", "DeepLog belirteçli"),
           ("DeepLog belirteçsiz", "DeepLog belirteçli"), ("Isolation Forest", "PCA")]


def mcnemar(y, a, b):
    """b01: yalnız A doğru, b10: yalnız B doğru. n<=25 ise kesin binom testi, değilse süreklilik düzeltmeli ki-kare."""
    da, db = (a == y), (b == y)
    n01, n10 = int((da & ~db).sum()), int((~da & db).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    if n <= 25:
        return n01, n10, binomtest(n01, n, 0.5).pvalue
    ist = (abs(n01 - n10) - 1) ** 2 / n
    return n01, n10, float(chi2.sf(ist, 1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--veri", required=True); ap.add_argument("--cikti", default="cikti")
    a = ap.parse_args(); c = a.cikti
    diziler, y = veri_yukle(a.veri)
    T = lambda k, s: np.load(f"{c}/tahmin/{k}_s{s}.npy").astype(int)

    # Son tablo
    satir = []
    for ad, k in MODELLER.items():
        m = np.array([olc(y[bol(y, s)[2]], T(k, s))[:3] for s in TOHUMLAR])
        satir.append({"Model": ad, **{f"{o}_ort": m[:, i].mean() for i, o in enumerate("P R F1".split())},
                      **{f"{o}_ss": m[:, i].std(ddof=1) for i, o in enumerate("P R F1".split())},
                      **{f"F1_t{s}": m[j, 2] for j, s in enumerate(TOHUMLAR)}})
    son = pd.DataFrame(satir); son.round(4).to_csv(f"{c}/son_tablo.csv", index=False)
    print(son.round(3)[["Model", "P_ort", "P_ss", "R_ort", "R_ss", "F1_ort", "F1_ss"]].to_string(index=False))

    # McNemar
    mc = []
    for s in TOHUMLAR:
        yt = y[bol(y, s)[2]]
        for A, B in CIFTLER:
            n01, n10, p = mcnemar(yt, T(MODELLER[A], s), T(MODELLER[B], s))
            mc.append({"Tohum": s, "A": A, "B": B, "Yalniz_A_dogru": n01, "Yalniz_B_dogru": n10, "p": p})
    mc = pd.DataFrame(mc); mc.to_csv(f"{c}/mcnemar.csv", index=False)
    print(mc.groupby(["A", "B"]).agg(Yalniz_A=("Yalniz_A_dogru", "mean"), Yalniz_B=("Yalniz_B_dogru", "mean"),
                                     p_en_buyuk=("p", "max")).to_string())

    # Tamamlayıcılık (tohum 0)
    tst = bol(y, 0)[2]; yt = y[tst]; an = yt == 1
    pc, dl = T("PCA", 0)[an] == 1, T("DeepLog_belirtecli", 0)[an] == 1
    tm = pd.DataFrame([{"Grup": "İkisi de yakaladı", "Blok": int((pc & dl).sum())},
                       {"Grup": "Yalnız PCA", "Blok": int((pc & ~dl).sum())},
                       {"Grup": "Yalnız DeepLog", "Blok": int((~pc & dl).sum())},
                       {"Grup": "İkisi de kaçırdı", "Blok": int((~pc & ~dl).sum())}])
    tm.to_csv(f"{c}/tamamlayicilik.csv", index=False); print(tm.to_string(index=False))

    # Sayım vektörü bir normal bloğunkiyle aynı olan anomaliler (tohum 0 test kümesi)
    X = sayim_matrisi(diziler)
    normal = set(map(tuple, X[y == 0].astype(int)))
    ayni = np.array([tuple(v) in normal for v in X[tst].astype(int)]) & (yt == 1)
    sat = [f"Tüm veride sayım vektörü bir normal bloğunkiyle aynı anomali: "
           f"{sum(tuple(v) in normal for v in X[y == 1].astype(int))}",
           f"Tohum 0 test kümesinde bu tür anomali: {int(ayni.sum())}"]
    for ad, k in MODELLER.items():
        sat.append(f"  {ad:20s}: {int((T(k, 0)[ayni] == 1).sum())} / {int(ayni.sum())} yakalandı")
    open(f"{c}/sayim_ayni_bloklar.txt", "w", encoding="utf-8").write("\n".join(sat) + "\n"); print("\n".join(sat))

    # Keşif: birleşik kural (ayar yok; yalnızca iki modelin VEYA'sı)
    bl = []
    for s in TOHUMLAR:
        yt = y[bol(y, s)[2]]
        p = olc(yt, np.maximum(T("PCA", s), T("DeepLog_belirtecli", s)))
        bl.append({"Tohum": s, "P": p[0], "R": p[1], "F1": p[2]})
    bl = pd.DataFrame(bl); bl.to_csv(f"{c}/birlesik.csv", index=False)
    print("Birleşik (PCA veya DeepLog belirteçli):", bl[["P", "R", "F1"]].agg(["mean", "std"]).round(3).to_string())


if __name__ == "__main__":
    main()
