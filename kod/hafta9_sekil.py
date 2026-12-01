"""Hafta 9 - Şekil 1: (a) aynı test blokları üzerinde dört modelin test F1 değerleri,
(b) tohum 0'da test anomalilerinin PCA ve belirteçli DeepLog tarafından yakalanması.
Kullanım: python hafta9_sekil.py --cikti ../cikti"""
import argparse
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd

GRI, MAVI, TURUNCU, KIRMIZI, MUREKKEP, IZGARA = "#B0B0B0", "#3B6BB5", "#DD8452", "#C44E52", "#222222", "#E6E6E6"
tr = lambda v, b=3: f"{v:.{b}f}".replace(".", ",")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cikti", default="cikti"); a = ap.parse_args()
    son = pd.read_csv(f"{a.cikti}/son_tablo.csv").set_index("Model")
    tm = pd.read_csv(f"{a.cikti}/tamamlayicilik.csv").set_index("Grup")["Blok"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#888888"})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.0), dpi=220, gridspec_kw={"width_ratios": [1.35, 1]})

    sira = ["Isolation Forest", "PCA", "DeepLog belirteçsiz", "DeepLog belirteçli"]
    etiket = ["Isolation\nForest", "PCA", "DeepLog\nbelirteçsiz", "DeepLog\nbelirteçli"]
    renk = [GRI, MAVI, GRI, TURUNCU]
    x = np.arange(4)
    a1.yaxis.grid(True, color=IZGARA, lw=0.8); a1.set_axisbelow(True)
    ort = [son.loc[m, "F1_ort"] for m in sira]; ss = [son.loc[m, "F1_ss"] for m in sira]
    a1.bar(x, ort, 0.58, color=renk, yerr=ss, capsize=3, error_kw={"lw": 1, "ecolor": "#555555"})
    for i, m in enumerate(sira):
        v = son.loc[m, [f"F1_t{s}" for s in range(5)]].values.astype(float)
        a1.scatter(i + np.linspace(-0.13, 0.13, 5), v, s=9, color="white", edgecolor=MUREKKEP, lw=0.6, zorder=3)
        a1.text(i, max(ort[i] + ss[i], v.max()) + 0.03, tr(ort[i]), ha="center", fontsize=7.5)
    a1.set_xticks(x, etiket, fontsize=7.5); a1.set_ylim(0, 1.1); a1.set_ylabel("Test F1")
    a1.set_yticks([0, .2, .4, .6, .8, 1.0], [tr(v, 1) for v in [0, .2, .4, .6, .8, 1.0]])
    a1.set_title("(a) Aynı test blokları, 5 tekrar (noktalar: tekrarlar)", fontsize=8)

    gr = ["İkisi de yakaladı", "Yalnız PCA", "Yalnız DeepLog", "İkisi de kaçırdı"]
    rk = [MAVI, "#8FAADC", TURUNCU, KIRMIZI]
    vals = [int(tm[g]) for g in gr]; top = sum(vals)
    a2.xaxis.grid(True, color=IZGARA, lw=0.8); a2.set_axisbelow(True)
    a2.barh(np.arange(4)[::-1], vals, color=rk, height=0.6)
    for i, v in zip(np.arange(4)[::-1], vals):
        a2.text(v + top * 0.01, i, f"{v:,}".replace(",", ".") + f" (%{100 * v / top:.1f})".replace(".", ","),
                va="center", fontsize=7.3)
    a2.set_yticks(np.arange(4)[::-1], gr, fontsize=7.5); a2.set_xlim(0, top * 1.25)
    a2.set_xlabel("Test anomalisi (blok)")
    a2.set_title(f"(b) Tohum 0: {top:,} test anomalisi".replace(",", "."), fontsize=8)
    fig.tight_layout(); fig.savefig(f"{a.cikti}/sekil1.png")
    print("ok")


if __name__ == "__main__":
    main()
