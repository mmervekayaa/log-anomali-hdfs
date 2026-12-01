"""Hafta 9 - Isolation Forest ve PCA deneyleri (6. haftadaki düzenin aynısı), ortak bölmeyle.
Ek olarak seçilen ayarın her tohumdaki test tahminleri kaydedilir (McNemar testi için).
Kullanım: python hafta9_if_pca.py --veri ../veri --out ../cikti"""
import argparse, itertools, os, time
import numpy as np, pandas as pd
from scipy.stats import norm
from sklearn.ensemble import IsolationForest
from ortak import veri_yukle, bol, sayim_matrisi, olc, TOHUMLAR


class PCADedektor:
    """Xu vd. (2009): artık uzaydaki kare hata (SPE) + Q-istatistiği eşiği (Jackson & Mudholkar, 1979)."""
    def __init__(self, varyans=0.95, alfa=0.001, tfidf=True):
        self.varyans, self.alfa, self.tfidf = varyans, alfa, tfidf

    def fit(self, X):
        n = X.shape[0]
        if self.tfidf:
            self.idf = np.log(n / np.maximum((X > 0).sum(0), 1)).astype(np.float32)
            X = X * self.idf
        self.ort = X.mean(0)
        Xc = X - self.ort
        lam, V = np.linalg.eigh((Xc.T @ Xc) / n)
        s = np.argsort(lam)[::-1]; lam, V = np.clip(lam[s], 0, None), V[:, s]
        self.k = int(np.searchsorted(np.cumsum(lam) / lam.sum(), self.varyans) + 1)
        P = V[:, :self.k]
        self.C = np.eye(X.shape[1], dtype=np.float32) - P @ P.T
        a = lam[self.k:]; f1, f2, f3 = a.sum(), (a ** 2).sum(), (a ** 3).sum()
        h0 = 1.0 - 2.0 * f1 * f3 / (3.0 * f2 ** 2); c = norm.ppf(1 - self.alfa)
        self.esik = f1 * (c * np.sqrt(2 * f2 * h0 ** 2) / f1 + 1 + f2 * h0 * (h0 - 1) / f1 ** 2) ** (1.0 / h0)
        return self

    def predict(self, X):
        if self.tfidf:
            X = X * self.idf
        return ((((X - self.ort) @ self.C) ** 2).sum(1) > self.esik).astype(int)


AYAR = {
    "IF": [{"contamination": c, "n_estimators": n} for c, n in itertools.product(["auto", 0.01, 0.02, 0.03, 0.05, 0.10], [100, 200])],
    "PCA": [{"varyans": v, "alfa": a, "tfidf": t} for v, a, t in itertools.product([0.90, 0.95, 0.99], [0.01, 0.001, 0.0001], [True, False])],
}


def ad(model, ay):
    if model == "IF":
        return f"IF c={ay['contamination']} n={ay['n_estimators']}"
    return f"PCA var={ay['varyans']} a={ay['alfa']} tfidf={'var' if ay['tfidf'] else 'yok'}"


def kur(model, ay, tohum, X):
    if model == "IF":
        m = IsolationForest(n_estimators=ay["n_estimators"], contamination=ay["contamination"],
                            random_state=tohum, n_jobs=-1).fit(X)
        return lambda Z: (m.predict(Z) == -1).astype(int)
    return PCADedektor(**ay).fit(X).predict


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--veri", required=True); ap.add_argument("--out", default="cikti")
    a = ap.parse_args(); os.makedirs(f"{a.out}/tahmin", exist_ok=True)
    diziler, y = veri_yukle(a.veri); X = sayim_matrisi(diziler)
    print(f"{len(y):,} blok, {y.sum():,} anomali", flush=True)
    kayit, tah = [], {}
    t0 = time.time()
    for tohum in TOHUMLAR:
        egt, dog, tst = bol(y, tohum)
        for model, liste in AYAR.items():
            for ay in liste:
                f = kur(model, ay, tohum, X[egt])
                pv, pt = f(X[dog]), f(X[tst])
                v, t = olc(y[dog], pv), olc(y[tst], pt)
                kayit.append({"Model": model, "Ayar": ad(model, ay), "Tohum": tohum,
                              "Dog_P": v[0], "Dog_R": v[1], "Dog_F1": v[2],
                              "Test_P": t[0], "Test_R": t[1], "Test_F1": t[2], "TP": t[3], "FP": t[4], "FN": t[5]})
                tah[(ad(model, ay), tohum)] = pt
        print(f"tohum {tohum} bitti ({time.time() - t0:.0f} sn)", flush=True)
    df = pd.DataFrame(kayit); df.to_csv(f"{a.out}/if_pca_tum_denemeler.csv", index=False)
    oz = df.drop(columns=["Tohum"]).groupby(["Model", "Ayar"]).agg(["mean", "std"])
    oz.columns = [f"{c}_{s}" for c, s in oz.columns]; oz = oz.reset_index()
    oz.to_csv(f"{a.out}/if_pca_ayar_ozeti.csv", index=False)
    for model in AYAR:
        en = oz[oz.Model == model].sort_values("Dog_F1_mean", ascending=False).iloc[0]
        print(f"{model} seçilen: {en.Ayar} | test F1 {en.Test_F1_mean:.3f} ± {en.Test_F1_std:.3f} "
              f"P {en.Test_P_mean:.3f} R {en.Test_R_mean:.3f}")
        for tohum in TOHUMLAR:
            np.save(f"{a.out}/tahmin/{model}_s{tohum}.npy", tah[(en.Ayar, tohum)].astype(np.int8))
        pd.DataFrame({"Model": [model], "Ayar": [en.Ayar]}).to_csv(f"{a.out}/secilen_{model}.csv", index=False)
    print(f"Toplam {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
