# Arı Peteği Hücre Tespiti ve Sınıflandırma

Arı peteği fotoğraflarındaki hücreleri klasik görüntü işlemeyle bulan, her hücreyi 7 sınıftan birine
atayan ve petek için yavru / bal / polen oranlarını hesaplayan sistem. Sınıflandırmada iki yöntem
karşılaştırılır: **klasik** (renk + doku öznitelikleri + SVM) ve **CNN** (MobileNetV2, transfer öğrenme).

*Sayısal Görüntü İşleme dersi projesi.* Makale biçiminde rapor (PDF): **[outputs/petek_rapor.pdf](outputs/petek_rapor.pdf)** ·
Ayrıntılı sonuçlar: **[outputs/SONUCLAR.md](outputs/SONUCLAR.md)**

![Uçtan uca analiz örneği](outputs/figures/analiz/DSC_0837.png)

## Yöntem

1. **Hücre tespiti:** gri ton → CLAHE → Gauss bulanıklığı → Hough çember dönüşümü, ardından petek
   komşuluk filtresi (tek başına duran çemberler atılır).
2. **Kesit:** her hücre merkezinden 64x64 kesit.
3. **Sınıflandırma** (7 sınıf: capped = kapalı yavru, eggs, larves, honey, nectar, pollen, other):
   - Klasik: HSV/Lab renk histogramları, LBP ve GLCM doku öznitelikleri (130 öznitelik) + RBF SVM
   - CNN: ImageNet ağırlıklı MobileNetV2, 128x128 giriş, karışık hassasiyet (RTX 4060)
4. **Oranlar:** yavru = capped + eggs + larves, bal = honey + nectar, polen = pollen.

Eğitim/doğrulama ayrımı görüntü bazındadır (480 / 120 görüntü); SVM ve CNN aynı kesitlerle ve aynı
ayrımla değerlendirilir.

## Sonuçlar

| | Sonuç |
|---|---|
| Hücre tespiti (ayara katılmayan 11 test görüntüsü) | Precision 0,933 · Recall 0,861 · F1 0,896 |
| Sınıflandırma, doğrulama seti (9.908 hücre) | SVM accuracy 0,848 · **CNN accuracy 0,985** |
| Sınıflandırma, test seti (13 görüntü, 39.533 hücre) | SVM accuracy 0,738 · **CNN accuracy 0,894** |
| Uçtan uca oran hatası (Hough + CNN) | yavru 4,4 · bal 4,5 · polen 0,7 yüzde puanı |

Ayrıntılar, karışıklık matrisleri ve yorumlar için [SONUCLAR.md](outputs/SONUCLAR.md).

## Kurulum

Windows, Python 3.13, NVIDIA GPU (CUDA 12.8):

```bash
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python -m pip install -r requirements.txt
```

CNN eğitimi ve CNN ile analiz için GPU gerekir; diğer adımlar CPU'da çalışır.

## Veri

DeepBee veri seti (Alves vd., 2020). Görüntüler repoda yoktur (~7 GB): `INDIR.bat` (ya da
`indir.ps1`) 600 eğitim görüntüsünü `train_images/`, 13 test görüntüsünü `test_images/` altına indirir.

| Dosya | İçerik |
|---|---|
| `labels_train.csv` | başlıksız: id, x, y, sınıf, görüntü adı (`dontcare` = other) |
| `labels_test.csv` | id, x, y, yarıçap, sınıf no, sınıf adı, görüntü adı; görüntüdeki tüm hücreler etiketli |
| `labeled_urls.csv` | kullanılan 600 eğitim görüntüsü ve indirme adresleri |

Etiket dosyaları [DeepBee-source](https://github.com/AvsThiago/DeepBee-source) reposundan olduğu gibi
alınmıştır; görüntü adresleri de aynı kaynaktandır. Bu dosyalar DeepBee'nin MIT lisansıyla dağıtılır:
[LICENSE-DeepBee](LICENSE-DeepBee).

## Çalıştırma

Proje kökünden, sırayla:

```bash
.venv\Scripts\python src\veri_incele.py            # veri özeti, sınıf dağılımı
.venv\Scripts\python src\etiket_ciz.py             # örnek görüntülerde etiketler
.venv\Scripts\python src\kesit_cikar.py            # 64x64 kesitler + görüntü bazlı ayrım
.venv\Scripts\python src\hucre_tespit.py           # Hough ayarı + tespit değerlendirmesi
.venv\Scripts\python src\klasik_siniflandirici.py  # öznitelikler + SVM
.venv\Scripts\python src\cnn_egit.py               # MobileNetV2 eğitimi (GPU)
.venv\Scripts\python src\karsilastir.py            # SVM ve CNN karşılaştırması
.venv\Scripts\python src\sayim_degerlendir.py      # uçtan uca sayım hatası (MAE)
```

Tek bir petek fotoğrafını analiz etmek için (eğitilmiş modeller `outputs/models/` altında hazır):

```bash
.venv\Scripts\python src\petek_analiz.py "test_images\DSC_0837.JPG"
```

Çıktı: sınıf sayıları, yavru / bal / polen yüzdeleri ve `outputs/figures/analiz/` altında işaretli görsel.
`--model svm` ile klasik yöntem kullanılır.

## Proje yapısı

```
src/                  kod: her aşama ayrı betik, ortak.py ortak ayarlar (yollar, sınıflar, renkler)
outputs/
  petek_rapor.pdf     makale biçiminde proje raporu
  SONUCLAR.md         ayrıntılı sonuç raporu
  ayrim.csv           görüntü bazında eğitim/doğrulama ayrımı
  figures/            grafikler; tespit/ ve analiz/ altında görüntü başına görseller
  metrics/            metrikler (csv, json)
  models/             svm.joblib, mobilenetv2_en_iyi.pt
```

`outputs/patches/` (kesitler) ve `outputs/features/` (öznitelikler) büyük olduğu için repoda yoktur;
`kesit_cikar.py` ve `klasik_siniflandirici.py` bunları yeniden üretir.

## Kaynak

Alves vd. (2020), *Automatic detection and classification of honey bee comb cells using deep learning*,
Computers and Electronics in Agriculture 170, 105244. https://github.com/AvsThiago/DeepBee-source

## Lisans

Kod ve `outputs/` altındaki çıktılar [MIT lisansıyla](LICENSE) dağıtılır. Etiket dosyaları ve görüntü
adresleri DeepBee-source'a aittir ve kendi MIT lisansıyla gelir ([LICENSE-DeepBee](LICENSE-DeepBee)).
Görüntüler repoda yoktur; DeepBee'nin verdiği adreslerden indirilir.
