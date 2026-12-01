"""
drain3 ayrıştırmasının HDFS_100k üzerinde satır ve BLOK bazında kontrolü.

Girdi : HDFS_100k.log_structured.csv (loglizer deposu; Content + referans EventId)
Ayarlar (6. haftadan beri): benzerlik eşiği 0,9, ağaç derinliği 4,
        maskeleme: ardışık blok listesi, <BLK>, <IP> (IP listeleri dahil), <PATH>, <NUM>

drain3 küme numaraları referans olay numaralarıyla aynı sayı değildir. Bu yüzden her drain3
kümesi, satırlarının çoğunluğunun ait olduğu referans olaya eşlenir (çoğunluk eşlemesi).
Sonra her blok için (eşlenmiş) olay sayım vektörü referanstakiyle karşılaştırılır.

Kullanım: python ayristirma_kontrol.py --csv ../veri/HDFS_100k.log_structured.csv --out ../cikti/ayristirma
Çıktılar: kume_eslemesi.csv, ozet.txt
"""
import argparse, os, re
from collections import Counter, defaultdict
import pandas as pd
from drain3 import TemplateMiner
from drain3.template_miner_config import TemplateMinerConfig
from drain3.masking import MaskingInstruction

BLK_RE = re.compile(r"blk_-?\d+")


def miner(sim_th=0.9, depth=4):
    c = TemplateMinerConfig(); c.drain_sim_th = sim_th; c.drain_depth = depth; c.profiling_enabled = False
    c.masking_instructions = [
        MaskingInstruction(r"blk_-?\d+(?:\s+blk_-?\d+)+", "BLKLIST"),
        MaskingInstruction(r"blk_-?\d+", "BLK"),
        # 8. hafta düzeltmesi: tek IP, boşlukla ya da virgülle ayrılmış IP listeleri aynı <IP> belirtecine
        MaskingInstruction(r"/?\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?(?:,?\s+/?\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}(:\d+)?)*", "IP"),
        MaskingInstruction(r"(/[\w.\-]+)+/?", "PATH"),
        MaskingInstruction(r"(?<![A-Za-z])\d+(?![A-Za-z])", "NUM"),
    ]
    return TemplateMiner(config=c)


def ga(tahmin, gercek):
    """Grouping Accuracy (Zhu vd., 2019)."""
    t_g, r_g = defaultdict(set), defaultdict(set)
    for i, (t, r) in enumerate(zip(tahmin, gercek)):
        t_g[t].add(i); r_g[r].add(i)
    dogru = sum(len(s) for s in t_g.values() if any(s == r_g[gercek[next(iter(s))]] for _ in [0]))
    return dogru / len(gercek)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--csv", required=True); ap.add_argument("--out", default="cikti/ayristirma")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.csv)
    tm = miner()
    df["Kume"] = [tm.add_log_message(s)["cluster_id"] for s in df["Content"]]
    sablon = {c.cluster_id: c.get_template() for c in tm.drain.clusters}

    # Satır bazında
    satir_ga = ga(df["Kume"].tolist(), df["EventId"].tolist())

    # Çoğunluk eşlemesi
    tablo = df.groupby(["Kume", "EventId"]).size().rename("n").reset_index()
    es = tablo.sort_values("n", ascending=False).drop_duplicates("Kume").set_index("Kume")
    toplam = df.groupby("Kume").size()
    esleme = pd.DataFrame({"Kume": toplam.index, "Satir": toplam.values,
                           "Referans_olay": es.loc[toplam.index, "EventId"].values,
                           "Saflik": (es.loc[toplam.index, "n"].values / toplam.values).round(4),
                           "Sablon": [sablon[k] for k in toplam.index]})
    esleme.to_csv(f"{a.out}/kume_eslemesi.csv", index=False, encoding="utf-8-sig")
    m = dict(zip(esleme["Kume"], esleme["Referans_olay"]))
    df["Eslenen"] = df["Kume"].map(m)
    satir_eslesme = (df["Eslenen"] == df["EventId"]).mean()

    # Blok bazında
    ref, tah = defaultdict(Counter), defaultdict(Counter)
    for s, r, t in zip(df["Content"], df["EventId"], df["Eslenen"]):
        for b in set(BLK_RE.findall(s)):
            ref[b][r] += 1; tah[b][t] += 1
    bloklar = list(ref)
    ayni = sum(ref[b] == tah[b] for b in bloklar)
    farkli = [b for b in bloklar if ref[b] != tah[b]]
    bolunen = esleme.groupby("Referans_olay").size()
    satirlar = [
        f"Satır sayısı                     : {len(df):,}",
        f"Referans olay sayısı             : {df['EventId'].nunique()}",
        f"drain3 şablon (küme) sayısı      : {len(sablon)}",
        f"Satır bazında gruplama doğruluğu : {satir_ga:.4f}",
        f"Çoğunluk eşlemesiyle doğru satır : {satir_eslesme:.4f}",
        f"Saflığı 1 olmayan küme sayısı    : {(esleme['Saflik'] < 1).sum()}",
        f"Birden fazla kümeye bölünen referans olay: {(bolunen > 1).sum()} ({', '.join(bolunen[bolunen > 1].index)})",
        f"Blok sayısı                      : {len(bloklar):,}",
        f"Sayım vektörü referansla AYNI    : {ayni:,} (%{100 * ayni / len(bloklar):.2f})",
        f"Sayım vektörü farklı             : {len(farkli):,}",
    ]
    open(f"{a.out}/ozet.txt", "w", encoding="utf-8").write("\n".join(satirlar) + "\n")
    print("\n".join(satirlar))


if __name__ == "__main__":
    main()
