# Sunucu Günlüklerinde Olağan Dışı Olayların Otomatik Tespiti

Fırat Üniversitesi Bilgisayar Mühendisliği, Mühendislik Tasarımı dersi, **24. Grup**
Melih Uz, Fadime Durna, Merve Kaya

HDFS sunucu loglarında (Loghub HDFS_v1, 575.059 blok, 16.838 anomali) üç yöntemi karşılaştırıyoruz:

- **Isolation Forest:** blok başına olay sayım vektörü üzerinde
- **PCA (Xu vd., 2009):** sayım vektörünün artık uzaydaki hatası (SPE) ve Q-istatistiği eşiği
- **DeepLog (Du vd., 2017):** LSTM ile bir sonraki olayın tahmini; dizi başı/sonu belirteçli sürüm

## Sonuçlar

Üç model aynı test blokları üzerinde ölçüldü: her tekrarda 172.518 blok, 5 tekrarın ortalaması ± standart sapma.

| Model | Precision | Recall | F1 |
|---|---|---|---|
| Isolation Forest (contamination = 0,03) | 0,753 ± 0,037 | 0,616 ± 0,032 | 0,677 ± 0,025 |
| PCA (%99 varyans, α = 0,01, TF-IDF yok) | 0,947 ± 0,002 | 0,971 ± 0,002 | **0,959 ± 0,002** |
| DeepLog, belirteçsiz | 0,878 ± 0,025 | 0,406 ± 0,102 | 0,551 ± 0,096 |
| DeepLog, belirteçli | 0,872 ± 0,047 | 0,771 ± 0,072 | 0,815 ± 0,026 |

- **McNemar testi:** Her tekrarda ve her model çiftinde p < 0,001 çıktı.
- **Tamamlayıcılık:** Tohum 0'da PCA'nın kaçırdığı 132 anomalinin hepsini DeepLog yakaladı.
- **Ayar seçimi:** IF ve PCA ayarları etiketli doğrulama kümesinde seçildi. Bu yüzden sonuçlar literatürdeki sabit ayarlı değerlerle doğrudan karşılaştırılamaz.

![Şekil 1](cikti/sekil1.png)

## Kurulum

```bash
conda create -n loganomali python=3.11
conda activate loganomali
pip install -r requirements.txt
```

## Çalıştırma

Komutlar `kod/` klasöründe çalıştırılır.

```bash
python veri_indir.py --hedef ../veri                                       # açık veri dosyaları (~50 MB)
python ayristirma_kontrol.py --csv ../veri/HDFS_100k.log_structured.csv --out ../cikti/ayristirma
python hafta9_if_pca.py --veri ../veri --out ../cikti                      # ~3 dk
python hafta9_deeplog.py --veri ../veri --surum temel --out ../cikti       # 5 tekrar, tekrar başına ~4 dk
python hafta9_deeplog.py --veri ../veri --surum belirtecli --out ../cikti  # 5 tekrar, tekrar başına ~8 dk
python hafta9_karsilastirma.py --veri ../veri --cikti ../cikti
python hafta9_sekil.py --cikti ../cikti
```

Süreler 2 çekirdekli bir işlemcide ölçüldü; GPU gerekmez.

## Tanıtım arayüzü (Streamlit)

```bash
cd kod
streamlit run streamlit_app.py -- --veri ../veri --cikti ../cikti
```

Arayüz iki şekilde kullanılabilir:

- **Test kümesinden blok:** Örneğin "yalnız DeepLog'un yakaladığı anomaliler" grubundan bir blok seçilir.
- **Kendi diziniz:** Olay numaralarından bir dizi yazılır.

Her blok için gösterilenler:

- üç modelin kararı
- PCA'nın SPE değeri ve eşiği
- DeepLog'un her olay için tahmin listesi; beklenmedik olaylar işaretlenir

Kullanılan DeepLog modeli `cikti/model/deeplog_belirtecli_s0.pt` dosyasıdır. Yeniden üretmek için:
`python hafta9_deeplog.py --veri ../veri --surum belirtecli --tohumlar 0 --kaydet --out ../cikti`

## Klasör yapısı

```
kod/
  ortak.py                 veri okuma, %60/%10/%30 bölme (tohum 0-4), sayım matrisi, ölçütler
  veri_indir.py            açık veri dosyalarını indirir
  ayristirma_kontrol.py    drain3 ayrıştırmasının HDFS_100k'ta referansla blok bazında kontrolü
  hafta9_if_pca.py         IF (12 ayar) ve PCA (18 ayar), 5 tekrar, doğrulama F1 ile seçim
  hafta9_deeplog.py        DeepLog, belirteçsiz/belirteçli, 5 tekrar
  hafta9_karsilastirma.py  son tablo, McNemar, tamamlayıcılık, birleşik kural
  hafta9_sekil.py          Şekil 1
  streamlit_app.py         tanıtım arayüzü
cikti/                     bütün sonuç dosyaları, test tahminleri ve arayüz modeli
veri/                      (git'e eklenmez) veri_indir.py ile doldurulur
```

## Veri kaynakları

- HDFS_v1: Loghub, https://github.com/logpai/loghub
- Blok olay dizileri (DeepLog çalışmasında kullanılan): https://github.com/donglee-afar/logdeep/tree/master/data/hdfs
- HDFS_100k (olay etiketli 104.815 satır): https://github.com/logpai/loglizer/tree/master/data/HDFS

## Sınırlılıklar

- Model deneylerinde Loghub şablonlarıyla hazırlanmış açık blok olay dizileri kullanıldı. Kendi drain3 ayrıştırmamız yalnızca 104.815 satırlık örnekte doğrulandı (25 şablon, GA 0,9993, 7.940 blokta birebir uyum).
- Tekrarların test kümeleri örtüşebilir; bu yüzden standart sapmalar bağımsız güven aralıkları değildir.
