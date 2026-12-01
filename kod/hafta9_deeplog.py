"""
Hafta 9 - DeepLog: beş tekrarlı deney, IF ve PCA ile ORTAK bölme (hafta8_deeplog.py temel alındı).

9. haftadaki değişiklikler:
  * bol() artık ortak.py içindeki, 6. haftadaki IF/PCA koduyla birebir aynı bölmeyi kullanıyor;
    böylece aynı tohumda üç model aynı test blokları üzerinde ölçülüyor.
  * Her tohumda seçilen g ile test tahminleri cikti/tahmin/ klasörüne kaydediliyor (McNemar testi için).

Veri  : logdeep deposundaki blok bazında HDFS olay dizileri
        (hdfs_train, hdfs_test_normal, hdfs_test_abnormal; toplam 575.059 blok)
Bölme : 5. haftadaki düzen - anomali oranı korunarak %60 eğitim / %10 doğrulama / %30 test
Eğitim: eğitim kümesindeki normal bloklardan rastgele 20.000 blok, 30 epok
Model : olay gömmesi (16) + 2 katmanlı LSTM (64 gizli birim) + tam bağlı katman
Karar : pencere h = 10; gerçek sonraki olay, modelin en olası g tahmini arasında değilse
        pencere anomali; bloğun en az bir anomali penceresi varsa blok anomali.
        g ∈ {1,2,3,5,7,9,11,13}, yalnızca doğrulama F1'ine göre seçilir (eşitlikte küçük g).

Sürümler (--surum):
  temel      : yalnızca tam 10 olaylık geçmişi olan olaylar tahmin edilir.
               10 veya daha az olaylı bloklarda hiç pencere oluşmaz ve blok normal sayılır.
  belirtecli : dizi başına 10 adet BAŞ belirteci, sonuna SON belirteci eklenir.
               Böylece her olay ve dizinin bitişi de tahmin edilir.

Kullanım:
  python hafta9_deeplog.py --veri ../veri --surum temel      --out ../cikti
  python hafta9_deeplog.py --veri ../veri --surum belirtecli --out ../cikti
Çıktılar (--out/<surum>/):
  tekrarlar.csv  : her tohum için seçilen g ve doğrulama/test P, R, F1
  g_tablosu.csv  : her tohum ve her g için doğrulama/test ölçütleri
  kayip.csv      : epok başına eğitim kaybı
  kacirilan.csv  : tohum 0'da test anomalilerinin dizi uzunluğuna göre yakalanma durumu
  ozet.csv       : test ölçütlerinin ortalama ± örnek standart sapması
"""
import argparse, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from ortak import bol, veri_yukle

H, G_ADAY = 10, [1, 2, 3, 5, 7, 9, 11, 13]
N_OLAY = 28                      # olay kimlikleri 1..28
BAS, SON = 29, 30                # özel belirteçler (0 kullanılmıyor)
N_GIRDI, N_SINIF = 31, 31


def hazirla(s, surum):
    return np.r_[np.full(H, BAS), s, SON] if surum == "belirtecli" else s


def pencereler(diziler, surum):
    """Her dizi için (geçmiş, sonraki) çiftleri ve hangi bloğa ait olduklarını döndürür."""
    X, Y, B = [], [], []
    for b, s in enumerate(diziler):
        t = hazirla(s, surum)
        if len(t) <= H:
            continue
        w = np.lib.stride_tricks.sliding_window_view(t, H + 1)
        X.append(w[:, :H]); Y.append(w[:, H]); B.append(np.full(len(w), b))
    if not X:
        return np.empty((0, H), int), np.empty(0, int), np.empty(0, int)
    return np.vstack(X), np.concatenate(Y), np.concatenate(B)


class DeepLog(nn.Module):
    def __init__(self):
        super().__init__()
        self.gom = nn.Embedding(N_GIRDI, 16)
        self.lstm = nn.LSTM(16, 64, num_layers=2, batch_first=True)
        self.cikis = nn.Linear(64, N_SINIF)

    def forward(self, x):
        o, _ = self.lstm(self.gom(x))
        return self.cikis(o[:, -1])


def egit(X, Y, tohum, epok, kayit):
    torch.manual_seed(tohum)
    m = DeepLog(); opt = torch.optim.Adam(m.parameters(), lr=1e-3); kf = nn.CrossEntropyLoss()
    Xt, Yt = torch.from_numpy(X), torch.from_numpy(Y)
    rng = np.random.default_rng(tohum)
    for e in range(epok):
        m.train(); sira = rng.permutation(len(X)); top = 0.0
        for i in range(0, len(X), 1024):
            j = torch.from_numpy(sira[i:i + 1024])
            opt.zero_grad(); k = kf(m(Xt[j]), Yt[j]); k.backward(); opt.step()
            top += k.item() * len(j)
        kayit.append({"Epok": e + 1, "Kayip": top / len(X)})
    return m


@torch.no_grad()
def blok_sira(m, diziler, surum):
    """Her blok için: pencerelerdeki gerçek sonraki olayın tahmin sırasının en büyüğü (0 tabanlı).
    Pencere yoksa -1. Blok, en_buyuk_sira >= g ise anomali sayılır."""
    m.eval()
    X, Y, B = pencereler(diziler, surum)
    sonuc = np.full(len(diziler), -1)
    if len(X) == 0:
        return sonuc
    ux, ters = np.unique(X, axis=0, return_inverse=True)       # aynı geçmişler bir kez hesaplanır
    sira_tablo = np.empty((len(ux), N_SINIF), dtype=np.int64)
    for i in range(0, len(ux), 8192):
        lo = m(torch.from_numpy(ux[i:i + 8192]))
        o = torch.argsort(lo, dim=1, descending=True)
        r = torch.empty_like(o); r.scatter_(1, o, torch.arange(N_SINIF).expand_as(o))
        sira_tablo[i:i + 8192] = r.numpy()
    rank = sira_tablo[ters.ravel(), Y]
    np.maximum.at(sonuc, B, rank)
    return sonuc


def olc(y, t):
    tp = int(((t == 1) & (y == 1)).sum()); fp = int(((t == 1) & (y == 0)).sum()); fn = int(((t == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", required=True); ap.add_argument("--out", default="cikti")
    ap.add_argument("--surum", choices=["temel", "belirtecli"], default="belirtecli")
    ap.add_argument("--tohumlar", default="0,1,2,3,4")
    ap.add_argument("--kaydet", action="store_true", help="eğitilen modeli ve seçilen g'yi kaydet (arayüz için)")
    ap.add_argument("--blok", type=int, default=20000); ap.add_argument("--epok", type=int, default=30)
    a = ap.parse_args()
    out = f"{a.out}/{a.surum}"; os.makedirs(out, exist_ok=True)
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    diziler, y = veri_yukle(a.veri)
    print(f"{len(diziler):,} blok, {y.sum():,} anomali; sürüm={a.surum}", flush=True)

    tekrar, gtab, kayip_all, kac = [], [], [], None
    for tohum in map(int, a.tohumlar.split(",")):
        t0 = time.time()
        tr, va, te = bol(y, tohum)
        normal_tr = tr[y[tr] == 0]
        sec = np.random.default_rng(tohum).choice(normal_tr, size=min(a.blok, len(normal_tr)), replace=False)
        X, Y, _ = pencereler([diziler[i] for i in sec], a.surum)
        kayit = []
        m = egit(X, Y, tohum, a.epok, kayit)
        for k in kayit: kayip_all.append({"Tohum": tohum, **k})
        sva = blok_sira(m, [diziler[i] for i in va], a.surum)
        ste = blok_sira(m, [diziler[i] for i in te], a.surum)
        satir = []
        for g in G_ADAY:
            v = olc(y[va], (sva >= g).astype(int)); t = olc(y[te], (ste >= g).astype(int))
            satir.append({"Tohum": tohum, "g": g, "Val_P": v[0], "Val_R": v[1], "Val_F1": v[2],
                          "Test_P": t[0], "Test_R": t[1], "Test_F1": t[2], "TP": t[3], "FP": t[4], "FN": t[5]})
        gtab += satir
        en = max(satir, key=lambda r: (r["Val_F1"], -r["g"]))
        os.makedirs(f"{a.out}/tahmin", exist_ok=True)
        np.save(f"{a.out}/tahmin/DeepLog_{a.surum}_s{tohum}.npy", (ste >= en["g"]).astype(np.int8))
        if a.kaydet:
            os.makedirs(f"{a.out}/model", exist_ok=True)
            torch.save({"durum": m.state_dict(), "g": int(en["g"]), "surum": a.surum},
                       f"{a.out}/model/deeplog_{a.surum}_s{tohum}.pt")
        tekrar.append({"Tohum": tohum, "Egitim_blok": len(sec), "Egitim_pencere": len(X), **{k: en[k] for k in en if k != "Tohum"},
                       "Sure_dk": round((time.time() - t0) / 60, 1)})
        print(f"tohum {tohum}: g={en['g']} test P={en['Test_P']:.3f} R={en['Test_R']:.3f} F1={en['Test_F1']:.3f} "
              f"({(time.time() - t0) / 60:.1f} dk, son kayıp {kayit[-1]['Kayip']:.4f})", flush=True)
        if kac is None:   # tohum 0: kaçırılan anomalilerin dizi uzunluğu
            ya = y[te] == 1; uz = np.array([len(diziler[i]) for i in te])
            tahmin = ste >= en["g"]
            df = pd.DataFrame({"Uzunluk": uz[ya], "Yakalandi": tahmin[ya]})
            df["Grup"] = np.where(df["Uzunluk"] <= H, "<=10 olay", ">10 olay")
            kac = df.groupby("Grup").agg(Blok=("Yakalandi", "size"), Yakalanan=("Yakalandi", "sum")).reset_index()
            kac["Kacirilan"] = kac["Blok"] - kac["Yakalanan"]
            kac.to_csv(f"{out}/kacirilan.csv", index=False)
        pd.DataFrame(tekrar).round(4).to_csv(f"{out}/tekrarlar.csv", index=False)
        pd.DataFrame(gtab).round(4).to_csv(f"{out}/g_tablosu.csv", index=False)
        pd.DataFrame(kayip_all).round(5).to_csv(f"{out}/kayip.csv", index=False)

    tk = pd.DataFrame(tekrar)
    oz = pd.DataFrame([{"Surum": a.surum, "Tekrar": len(tk),
                        **{f"{o}_ort": tk[f"Test_{o}"].mean() for o in ["P", "R", "F1"]},
                        **{f"{o}_ss": tk[f"Test_{o}"].std(ddof=1) for o in ["P", "R", "F1"]}}])
    oz.round(4).to_csv(f"{out}/ozet.csv", index=False)
    print(oz.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
