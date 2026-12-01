"""
HDFS Log Anomali Tespiti - tanıtım arayüzü (24. Grup)

Bir HDFS bloğunun olay dizisini seçer ya da kendiniz yazarsınız; üç modelin
(Isolation Forest, PCA, DeepLog) kararını ve DeepLog'un hangi olayı beklenmedik bulduğunu gösterir.
Modeller tohum 0 bölmesinin eğitim kümesiyle kurulur (son karşılaştırmadaki ayarlar).

Çalıştırma (kod klasöründe):
    streamlit run streamlit_app.py -- --veri ../veri --cikti ../cikti
Gerekenler: veri/ içinde hdfs_train, hdfs_test_normal, hdfs_test_abnormal;
            cikti/model/deeplog_belirtecli_s0.pt  (python deeplog.py --surum belirtecli --tohumlar 0 --kaydet)
"""
import argparse, os, sys
import numpy as np, pandas as pd, streamlit as st, torch
from sklearn.ensemble import IsolationForest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ortak import veri_yukle, bol, sayim_matrisi, N_OLAY
from hafta9_if_pca import PCADedektor
from hafta9_deeplog import DeepLog, hazirla, H, BAS, SON

ap = argparse.ArgumentParser()
ap.add_argument("--veri", default="../veri"); ap.add_argument("--cikti", default="../cikti")
ARG = ap.parse_args(sys.argv[1:])

st.set_page_config(page_title="HDFS Log Anomali Tespiti", layout="wide")


@st.cache_resource(show_spinner="Veri yükleniyor ve modeller kuruluyor (yaklaşık 1 dakika)...")
def hazirlik(veri, cikti):
    diziler, y = veri_yukle(veri)
    X = sayim_matrisi(diziler)
    egt, dog, tst = bol(y, 0)
    iforest = IsolationForest(n_estimators=100, contamination=0.03, random_state=0, n_jobs=-1).fit(X[egt])
    pca = PCADedektor(varyans=0.99, alfa=0.01, tfidf=False).fit(X[egt])
    ck = torch.load(f"{cikti}/model/deeplog_belirtecli_s0.pt", map_location="cpu")
    dl = DeepLog(); dl.load_state_dict(ck["durum"]); dl.eval()
    return diziler, y, X, tst, iforest, pca, dl, ck["g"]


def spe(pca, x):
    return float((((x - pca.ort) @ pca.C) ** 2).sum())


@torch.no_grad()
def deeplog_incele(dl, dizi, g):
    t = hazirla(np.asarray(dizi, dtype=np.int64), "belirtecli")
    w = np.lib.stride_tricks.sliding_window_view(t, H + 1)
    lo = dl(torch.from_numpy(np.ascontiguousarray(w[:, :H])))
    gercek = torch.from_numpy(np.ascontiguousarray(w[:, H]))
    sira = (lo > lo.gather(1, gercek[:, None])).sum(1).numpy()
    tahmin = torch.topk(lo, g, dim=1).indices.numpy()
    ad = lambda e: "SON" if e == SON else ("BAŞ" if e == BAS else f"E{e}")
    df = pd.DataFrame({"Sıra": range(1, len(w) + 1),
                       "Gelen olay": [ad(e) for e in w[:, H]],
                       "Tahmindeki yeri": sira + 1,
                       f"Modelin ilk {g} tahmini": [", ".join(ad(e) for e in r) for r in tahmin]})
    df["Durum"] = np.where(sira >= g, "BEKLENMEDİK", "beklenen")
    return df, bool((sira >= g).any())


def karar_kutusu(kol, ad, anomali, aciklama):
    kol.metric(ad, "ANOMALİ" if anomali else "normal")
    kol.caption(aciklama)


def blogu_goster(dizi, etiket, iforest, pca, dl, g):
    x = sayim_matrisi([np.asarray(dizi, dtype=np.int64)])
    k1, k2, k3, k4 = st.columns(4)
    if etiket is None:
        k1.metric("Gerçek etiket", "bilinmiyor")
    else:
        k1.metric("Gerçek etiket", "ANOMALİ" if etiket else "normal")
    k1.caption(f"{len(dizi)} olay")
    karar_kutusu(k2, "Isolation Forest", iforest.predict(x)[0] == -1,
                 f"Skor: {iforest.score_samples(x)[0]:.3f} (düşük = aykırı)")
    s = spe(pca, x[0])
    karar_kutusu(k3, "PCA", s > pca.esik, f"SPE = {s:.2f}, eşik = {pca.esik:.2f}")
    df, dl_anomali = deeplog_incele(dl, dizi, g)
    karar_kutusu(k4, "DeepLog (belirteçli)", dl_anomali, f"g = {g}; {int((df.Durum == 'BEKLENMEDİK').sum())} beklenmedik olay")

    st.markdown("**Olay dizisi:** " + " → ".join(f"E{e}" for e in dizi))
    sol, sag = st.columns([1, 1.4])
    with sol:
        st.markdown("**Olay sayıları** (IF ve PCA bunu görür)")
        sayi = pd.Series(x[0], index=[f"E{i + 1}" for i in range(N_OLAY)])
        st.bar_chart(sayi[sayi > 0])
    with sag:
        st.markdown("**DeepLog adım adım** (her olay, kendinden önceki 10 olaya göre tahmin edilir)")
        st.dataframe(df.style.apply(lambda r: ["background-color: #f8d7da" if r.Durum == "BEKLENMEDİK" else ""] * len(r),
                                    axis=1), hide_index=True, height=360)


st.title("HDFS Log Anomali Tespiti")
st.caption("24. Grup · Mühendislik Tasarımı · Isolation Forest, PCA ve DeepLog karşılaştırması (HDFS_v1, 575.059 blok)")

if not os.path.exists(f"{ARG.cikti}/model/deeplog_belirtecli_s0.pt"):
    st.error("DeepLog model dosyası bulunamadı. Önce: python hafta9_deeplog.py --veri ../veri --surum belirtecli "
             "--tohumlar 0 --kaydet --out ../cikti")
    st.stop()

diziler, y, X, tst, iforest, pca, dl, g = hazirlik(ARG.veri, ARG.cikti)

sekme1, sekme2, sekme3 = st.tabs(["Test kümesinden blok incele", "Kendi dizini dene", "Sonuçlar"])

with sekme1:
    @st.cache_data(show_spinner="Test kümesindeki kararlar hesaplanıyor...")
    def test_kararlari():
        pi = (iforest.predict(X[tst]) == -1).astype(int)
        pp = pca.predict(X[tst])
        yol = f"{ARG.cikti}/tahmin/DeepLog_belirtecli_s0.npy"
        pd_ = np.load(yol).astype(int) if os.path.exists(yol) else np.zeros(len(tst), int)
        return pi, pp, pd_
    pi, pp, pdl = test_kararlari()
    yt = y[tst]
    gruplar = {
        "Normal blok": yt == 0,
        "Anomali: PCA ve DeepLog ikisi de yakaladı": (yt == 1) & (pp == 1) & (pdl == 1),
        "Anomali: yalnız PCA yakaladı": (yt == 1) & (pp == 1) & (pdl == 0),
        "Anomali: yalnız DeepLog yakaladı": (yt == 1) & (pp == 0) & (pdl == 1),
        "Anomali: ikisi de kaçırdı": (yt == 1) & (pp == 0) & (pdl == 0),
        "Normal ama yanlış alarm (PCA veya DeepLog)": (yt == 0) & ((pp == 1) | (pdl == 1)),
    }
    secim = st.selectbox("Blok grubu", list(gruplar), format_func=lambda k: f"{k} ({int(gruplar[k].sum()):,} blok)".replace(",", "."))
    adaylar = tst[gruplar[secim]]
    if len(adaylar) == 0:
        st.info("Bu grupta blok yok.")
    else:
        if "no" not in st.session_state or st.session_state.get("grup") != secim:
            st.session_state.grup, st.session_state.no = secim, 0
        c1, c2 = st.columns([1, 4])
        if c1.button("Rastgele blok seç"):
            st.session_state.no = int(np.random.randint(len(adaylar)))
        no = c2.number_input("Gruptaki sıra", 0, len(adaylar) - 1, st.session_state.no)
        b = adaylar[int(no)]
        blogu_goster(diziler[b], int(y[b]), iforest, pca, dl, g)

with sekme2:
    st.markdown("Olay numaralarını (1–28) boşlukla ayırarak yazın. Varsayılan dizi, veri setindeki tipik bir normal bloktur.")
    ornek = " ".join(map(str, diziler[int(tst[y[tst] == 0][0])]))
    metin = st.text_area("Olay dizisi", ornek, height=80)
    try:
        dizi = [int(t) for t in metin.split()]
        if not dizi or min(dizi) < 1 or max(dizi) > N_OLAY:
            raise ValueError
        blogu_goster(dizi, None, iforest, pca, dl, g)
    except ValueError:
        st.warning("Lütfen 1 ile 28 arasında, boşlukla ayrılmış olay numaraları girin.")

with sekme3:
    if os.path.exists(f"{ARG.cikti}/son_tablo.csv"):
        son = pd.read_csv(f"{ARG.cikti}/son_tablo.csv")
        tablo = pd.DataFrame({"Model": son.Model,
                              **{o: [f"{m:.3f} ± {s:.3f}".replace(".", ",") for m, s in zip(son[f"{k}_ort"], son[f"{k}_ss"])]
                                 for o, k in [("Precision", "P"), ("Recall", "R"), ("F1", "F1")]}})
        st.markdown("**Aynı test blokları üzerinde, 5 tekrar (ortalama ± standart sapma)**")
        st.dataframe(tablo, hide_index=True)
    if os.path.exists(f"{ARG.cikti}/sekil1.png"):
        st.image(f"{ARG.cikti}/sekil1.png")
