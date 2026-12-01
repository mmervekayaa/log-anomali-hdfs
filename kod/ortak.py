"""Hafta 9 - Bütün modellerin ortak kullandığı veri okuma ve bölme fonksiyonları.
Bölme 5./6. haftadaki IF/PCA koduyla birebir aynıdır: önce %60 eğitim, kalan %40'ın
dörtte biri doğrulama (%10), geri kalanı test (%30); anomali oranı korunur."""
import numpy as np
from sklearn.model_selection import train_test_split

N_OLAY = 28
TOHUMLAR = [0, 1, 2, 3, 4]


def oku(yol):
    with open(yol) as f:
        return [np.array(l.split(), dtype=np.int64) for l in f if l.strip()]


def veri_yukle(klasor):
    """Sıra: hdfs_train + hdfs_test_normal (normal), hdfs_test_abnormal (anomali)."""
    normal = oku(f"{klasor}/hdfs_train") + oku(f"{klasor}/hdfs_test_normal")
    anomali = oku(f"{klasor}/hdfs_test_abnormal")
    y = np.r_[np.zeros(len(normal), int), np.ones(len(anomali), int)]
    return normal + anomali, y


def bol(y, tohum):
    idx = np.arange(len(y))
    egt, kalan = train_test_split(idx, train_size=0.6, stratify=y, random_state=tohum)
    dog, tst = train_test_split(kalan, train_size=0.25, stratify=y[kalan], random_state=tohum)
    return egt, dog, tst


def sayim_matrisi(diziler):
    X = np.zeros((len(diziler), N_OLAY), dtype=np.float32)
    for i, d in enumerate(diziler):
        np.add.at(X[i], d - 1, 1)
    return X


def olc(y, t):
    tp = int(((t == 1) & (y == 1)).sum()); fp = int(((t == 1) & (y == 0)).sum()); fn = int(((t == 0) & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0), tp, fp, fn
