"""Projede kullanılan açık veri dosyalarını ../veri klasörüne indirir.
  * logdeep deposu (DeepLog çalışmasının HDFS blok olay dizileri): hdfs_train, hdfs_test_normal, hdfs_test_abnormal
  * loglizer deposu: HDFS_100k.log_structured.csv (ayrıştırma kontrolü için)
Kullanım: python veri_indir.py --hedef ../veri"""
import argparse, os, urllib.request

DOSYALAR = {
    "hdfs_train": "https://raw.githubusercontent.com/donglee-afar/logdeep/master/data/hdfs/hdfs_train",
    "hdfs_test_normal": "https://raw.githubusercontent.com/donglee-afar/logdeep/master/data/hdfs/hdfs_test_normal",
    "hdfs_test_abnormal": "https://raw.githubusercontent.com/donglee-afar/logdeep/master/data/hdfs/hdfs_test_abnormal",
    "HDFS_100k.log_structured.csv": "https://raw.githubusercontent.com/logpai/loglizer/master/data/HDFS/HDFS_100k.log_structured.csv",
}

ap = argparse.ArgumentParser(); ap.add_argument("--hedef", default="../veri"); a = ap.parse_args()
os.makedirs(a.hedef, exist_ok=True)
for ad, url in DOSYALAR.items():
    yol = os.path.join(a.hedef, ad)
    if os.path.exists(yol):
        print("var:", ad); continue
    print("indiriliyor:", ad); urllib.request.urlretrieve(url, yol)
print("tamam")
