# Arı Peteği Hücre Tespiti ve Sınıflandırma — Sonuçlar

Sayısal Görüntü İşleme dersi projesi. Petek fotoğrafındaki hücreler klasik yöntemle
(CLAHE + Hough çember dönüşümü) bulunur, her hücre 7 sınıftan birine atanır ve petek için
yavru / bal / polen oranları raporlanır. Sınıflandırmada iki yöntem karşılaştırılır:
**klasik** (renk + doku öznitelikleri + SVM) ve **CNN** (MobileNetV2, transfer öğrenme).

Kaynak: Alves vd. (2020), *Automatic detection and classification of honey bee comb cells
using deep learning*, Computers and Electronics in Agriculture 170, 105244.

## Özet

| Aşama | Sonuç |
|---|---|
| Hücre tespiti (CLAHE + Hough, ayara katılmayan 11 test görüntüsü) | Precision 0,933 · Recall 0,861 · **F1 0,896** |
| Sınıflandırma, doğrulama seti (120 görüntü, 9.908 hücre) | SVM: accuracy 0,848, makro F1 0,843 · **CNN: accuracy 0,985, makro F1 0,986** |
| Sınıflandırma, bağımsız test seti (13 görüntü, 39.533 hücre, etiket konumları) | SVM: accuracy 0,738, makro F1 0,674 · **CNN: accuracy 0,894, makro F1 0,881** |
| Uçtan uca petek oranları (Hough + CNN, 13 test görüntüsü) | Ortalama mutlak hata: yavru 4,4 · bal 4,5 · polen 0,7 yüzde puanı |
| Uçtan uca toplam hücre sayısı | Görüntü başına ortalama 224 hücre fark (~3.041 hücrenin %7'si; çoğunlukla eksik sayım) |

En önemli bulgular:
1. CNN her sınıfta SVM'den iyi; en büyük fark **yumurta** sınıfında (doğrulama F1 0,976'ya karşı 0,562).
   Yumurta, boş hücrede küçük beyaz bir çubuk olduğu için renk histogramında boş hücreden (other)
   neredeyse ayırt edilemiyor.
2. İki model de bağımsız test setinde düşüyor. SVM daha çok düşüyor (makro F1 0,843 → 0,674), CNN daha
   az (0,986 → 0,881). Olası nedenler: test görüntülerinin 10'u eğitimde olmayan bir seriden
   (DSC_08xx, kırpılmış) geliyor ve testte belirsiz olanlar dahil peteğin her hücresi etiketli.
3. Hough açık hücreleri (yumurta, larva, nektar, polen) ~%98 oranında buluyor. **Kapalı bal**
   hücrelerinin ise yalnızca %45'ini buluyor: düz mum kapakta dairesel kenar zayıf.

---

## 1. Veri

| | Eğitim | Test |
|---|---|---|
| Görüntü | 600 (`labeled_urls.csv`) | 13 |
| Çözünürlük | hepsi 6000 x 4000 | 2'si 6000 x 4000, 11'i kırpılmış (13–16 MP) |
| Etiketli hücre | 48.985 (seyrek: görüntü başına ortanca 64) | 39.533 (görüntüdeki **tüm** hücreler) |

![Sınıf dağılımı](figures/sinif_dagilimi.png)

| Sınıf | Eğitim | % | Test | % |
|---|---:|---:|---:|---:|
| capped (kapalı yavru) | 4.147 | 8,5 | 7.138 | 18,1 |
| eggs (yumurta) | 3.829 | 7,8 | 2.989 | 7,6 |
| larves (larva) | 6.745 | 13,8 | 4.528 | 11,5 |
| honey (kapalı bal) | 5.662 | 11,6 | 2.943 | 7,4 |
| nectar (nektar) | 7.828 | 16,0 | 2.625 | 6,6 |
| pollen (polen) | 9.599 | 19,6 | 2.066 | 5,2 |
| other (diğer / boş) | 11.175 | 22,8 | 17.244 | 43,6 |

**Bulgular**
- Test dağılımı eğitimden farklı: testte "other" %43,6 (eğitimde %22,8), capped %18,1 (eğitimde %8,5).
  Eğitim etiketleri seyrek ve dengeli seçilmiş, test etiketleri ise peteğin tamamını kapsıyor.
- **Ölçek:** `labels_test.csv`'deki `radius` sütunu 15–18 px, ama komşu etiketler arasındaki
  mesafe hem eğitimde hem testte ~66–69 px. Yani gerçek hücre yarıçapı ~33 px; `radius`
  sütunu bunun yaklaşık yarısı. Eğitim ve test aynı ölçekte olduğu için ölçek düzeltmesi
  gerekmedi; 64x64 kesit tam olarak bir hücreyi kapsıyor. Tespit eşleşmesinde proje kuralı
  gereği yine etiketteki `radius` (≈16 px) kullanıldı; bu, hücre yarıçapının yarısı kadar
  sıkı bir ölçüttür.

Etiketlerin görüntü üzerindeki örnekleri: [1](figures/etiket_ornek_1.png),
[2](figures/etiket_ornek_2.png), [3](figures/etiket_ornek_3.png).

---

## 2. Hücre kesitleri ve eğitim/doğrulama ayrımı

- Her etiketli hücrenin merkezinden 64x64 kesit alındı (`outputs/patches/<sınıf>/<id>.png`);
  `dontcare` → `other`.
- Aynı görüntüde birbirine 10 px'ten yakın etiketler temizlendi: aynı sınıflıysa biri tutuldu,
  farklı sınıflıysa (33 çelişkili çift) ikisi de atıldı. Toplam 215 satır atıldı → **48.770 kesit**.
- Ayrım **görüntü bazında** (sabit tohum 42): 480 görüntü eğitim, 120 görüntü doğrulama
  (`outputs/ayrim.csv`). Aynı görüntünün hücreleri iki tarafa düşmez. SVM ve CNN aynı kesitleri ve
  aynı ayrımı kullanır.

| Sınıf | Eğitim | Doğrulama | Doğrulama % |
|---|---:|---:|---:|
| capped | 3.198 | 938 | 22,7 |
| eggs | 2.895 | 899 | 23,7 |
| larves | 5.326 | 1.367 | 20,4 |
| honey | 4.691 | 936 | 16,6 |
| nectar | 6.365 | 1.434 | 18,4 |
| pollen | 7.495 | 2.060 | 21,6 |
| other | 8.892 | 2.274 | 20,4 |
| **Toplam** | **38.862** | **9.908** | **20,3** |

![Örnek kesitler](figures/kesit_ornekleri.png)

Kesitlerde sınıfların görsel farkı açık: capped (sarı-kahve gözenekli kapak), honey (gri-beyaz
mum kapak), nectar (parlak sıvı), pollen (turuncu-kahve dolgu), eggs (boş hücrede küçük beyaz
çubuk), larves (hücre dibinde beyaz kıvrım), other (boş hücre).

---

## 3. Klasik hücre tespiti (CLAHE + Hough)

**Yöntem** ([hucre_tespit.py](../src/hucre_tespit.py)): görüntü yarıya küçültülür → gri ton →
CLAHE (yerel kontrast) → Gauss bulanıklığı → `cv2.HoughCircles` → koordinatlar 2 ile çarpılıp
orijinal ölçeğe döndürülür. Yarıçap aralığı ölçülen hücre aralığından türetildi
(küçük görüntüde 11–20 px). İsteğe bağlı **komşu filtresi**: petekte her hücrenin ~1 hücre
aralığı uzakta 6 komşusu olduğu için çevresinde en az 2 başka tespit bulunmayan çemberler
(tahta, arka plan) atılır.

**Ayar:** 648 parametre kombinasyonu (CLAHE sınırı, bulanıklık, Canny eşiği, oylama eşiği,
en az merkez mesafesi, komşu filtresi) **yalnızca 2 test görüntüsünde** denendi
(`FILE0634.JPG` ve `DSC_0818.JPG`, iki farklı kaynaktan birer görüntü). En iyisi:

| CLAHE | Bulanıklık | Canny (param1) | Oylama eşiği (param2) | En az mesafe | Komşu filtresi |
|---|---|---|---|---|---|
| 4,0 | 3x3 | 120 | 16 | 0,75 x hücre aralığı | açık |

**Değerlendirme:** tespit merkezi ile etiket merkezi arasındaki mesafe etiketteki yarıçaptan
küçükse eşleşme (bire bir). Ayara katılmayan **11 görüntüde** raporlandı.

| Görüntü | Etiket | Tespit | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DSC_2995 (BEE_HOPE) | 3.189 | 2.844 | 2.636 | 208 | 553 | 0,927 | 0,827 | 0,874 |
| DSC_3153 (BEE_HOPE) | 3.057 | 2.815 | 2.252 | 563 | 805 | 0,800 | 0,737 | 0,767 |
| DSC_0819 | 3.173 | 3.072 | 3.003 | 69 | 170 | 0,978 | 0,946 | 0,962 |
| DSC_0820 | 3.030 | 2.859 | 2.679 | 180 | 351 | 0,937 | 0,884 | 0,910 |
| DSC_0828 | 2.595 | 2.068 | 1.559 | 509 | 1.036 | 0,754 | 0,601 | 0,669 |
| DSC_0837 | 2.960 | 2.803 | 2.751 | 52 | 209 | 0,981 | 0,929 | 0,955 |
| DSC_0838 | 3.019 | 2.888 | 2.786 | 102 | 233 | 0,965 | 0,923 | 0,943 |
| DSC_0840 | 2.978 | 2.691 | 2.554 | 137 | 424 | 0,949 | 0,858 | 0,901 |
| DSC_0841 | 3.038 | 2.736 | 2.583 | 153 | 455 | 0,944 | 0,850 | 0,895 |
| DSC_0844 | 2.970 | 2.790 | 2.743 | 47 | 227 | 0,983 | 0,924 | 0,952 |
| DSC_0848 | 3.231 | 3.130 | 3.089 | 41 | 142 | 0,987 | 0,956 | 0,971 |
| **Toplam (11 rapor)** | **33.240** | **30.696** | **28.635** | **2.061** | **4.605** | **0,933** | **0,861** | **0,896** |
| Toplam (2 ayar) | 6.293 | 5.923 | 5.618 | 305 | 675 | 0,949 | 0,893 | 0,920 |

Ayar görüntülerindeki F1 (0,920) ile rapor görüntülerindeki F1 (0,896) birbirine yakın;
parametreler 2 görüntüye aşırı uymamış.

![Tespit metrikleri](figures/tespit_metrikleri.png)

**Hangi hücreler bulunuyor?** Sınıf başına tespit recall'u (11 rapor görüntüsü):

| Sınıf | Etiket | Bulunan | Recall |
|---|---:|---:|---:|
| capped | 7.039 | 5.903 | 0,839 |
| eggs | 2.439 | 2.410 | 0,988 |
| larves | 3.283 | 3.225 | 0,982 |
| honey | 2.344 | 1.045 | **0,446** |
| nectar | 2.611 | 2.570 | 0,984 |
| pollen | 2.066 | 2.033 | 0,984 |
| other | 13.458 | 11.449 | 0,851 |

**Bulgular**
- **Açık hücreler** (yumurta, larva, nektar, polen): koyu hücre içi ile açık renkli duvar arasında
  güçlü bir dairesel kenar var → recall ~%98.
- **Kapalı bal** (honey, recall %45): mum kapak düz ve açık renkli, dairesel kenar zayıf. Kaçırılan
  1.299 hücrenin 938'inde (%72) gerçek yarıçap (~33 px) içinde hiç çember yok; 361'inde (%28) çember
  var ama merkezi etiketteki yarıçaptan (~16 px) fazla kaymış. Kapalı bal oranı %51 olan DSC_3153'te
  F1 0,767.
- **Ölçütün etkisi**: eşleşme eşiği gerçek yarıçapa (~33 px) gevşetilirse F1 DSC_3153'te 0,767 → 0,876,
  11 görüntünün toplamında 0,896 → 0,935.
- **DSC_0828** (en kötü, F1 0,669): hücrelerin tamamı "other" etiketli; açık renkli ve düşük kontrastlı
  boş hücreler.
- **Yanlış tespitler**: tam çerçeveli BEE_HOPE görüntülerinde tahta ve talaş üzerinde kümeleniyor.
  Komşu filtresi tek başına duranları atıyor ama kümelenmiş yanlış tespitleri atamıyor. Makaledeki gibi
  bir petek bölütleme adımı bunları önlerdi.

Örnek tespit görselleri (yeşil: doğru, kırmızı: yanlış, sarı: kaçırılan):
[DSC_0819 (iyi, F1 0,962)](figures/tespit/DSC_0819.png) ·
[DSC_0828 (en kötü)](figures/tespit/DSC_0828.png) ·
[DSC_3153 (kapalı bal)](figures/tespit/BEE_HOPE%20GIMONDE%202016_07_28%20BL1_G%20DSC_3153.png) ·
tümü `figures/tespit/` altında.

---

## 4. Klasik sınıflandırıcı: renk + doku öznitelikleri + SVM

**Öznitelikler** ([klasik_siniflandirici.py](../src/klasik_siniflandirici.py)), her 64x64 kesitten 130
değer. Renk histogramları ve LBP yalnızca kesitin ortasındaki daire içinde (yarıçap 26 px) hesaplanır;
böylece köşelerdeki duvar ve komşu hücreler karışmaz.

| Grup | Öznitelik | Boyut |
|---|---|---:|
| Renk | HSV histogramı (H 16, S 8, V 8 kutu) | 32 |
| Renk | Lab histogramı (L 8, a 16, b 16 kutu) | 40 |
| Renk | 6 kanalın (H, S, V, L, a, b) ortalaması ve standart sapması | 12 |
| Doku | LBP "uniform" histogramı (P=8, R=1: 10 kutu; P=16, R=2: 18 kutu) | 28 |
| Doku | GLCM (32 gri düzey; mesafe 1, 2, 4; 4 yönün ortalaması): contrast, dissimilarity, homogeneity, energy, correlation, ASM | 18 |
| | **Toplam** | **130** |

**Model:** StandardScaler + RBF çekirdekli SVM. C ve gamma, eğitim setinden alınan 12.000 kesitlik
alt örnekte **görüntü bazlı** 3 katlı çapraz doğrulamayla seçildi (doğrulama seti seçimde kullanılmadı).
İlk ızgarada (C ≤ 100, gamma ≥ 0,002) en iyi nokta köşeye düştüğü için ızgara iki yöne genişletildi.
En iyisi **C = 1000, gamma = 0,0005** (CV accuracy 0,802). Ancak bu tek bir tepe değil, bir sırt:
(100; 0,002) → 0,799 ve (10; 0,008) → 0,798. Farklar CV standart sapmasından (~0,012) küçük; ilk
ızgaranın seçimi de doğrulamada 0,850 vermişti (şimdi 0,848). Yani ızgarayı daha da genişletmek
sonucu değiştirmez. Tam eğitim: 38.862 kesit, 139 sn, 12.598 destek vektörü.

**Doğrulama sonuçları** (9.908 kesit): accuracy **0,848**, makro F1 **0,843**

| Sınıf | Precision | Recall | F1 |
|---|---:|---:|---:|
| capped | 0,973 | 0,979 | 0,976 |
| eggs | 0,642 | 0,501 | **0,562** |
| larves | 0,834 | 0,817 | 0,826 |
| honey | 0,950 | 0,962 | 0,956 |
| nectar | 0,883 | 0,872 | 0,877 |
| pollen | 0,922 | 0,913 | 0,917 |
| other | 0,750 | 0,832 | 0,788 |

![SVM karışıklık matrisi](figures/karisiklik_svm.png)

Kapaklı hücreler (capped, honey) renk ve dokuyla çok iyi ayrılıyor (F1 > 0,95). Yumurtaların %33,5'i
"other", %10,9'u "larves" sanılıyor. Yumurta, boş hücrenin dibindeki birkaç piksellik beyaz bir çubuk;
histogramlar konum ve şekil bilgisini kaybettiği için bu küçük nesneyi yakalayamıyor.

---

## 5. CNN sınıflandırıcı: MobileNetV2 (transfer öğrenme)

**Kurulum** ([cnn_egit.py](../src/cnn_egit.py)): ImageNet ağırlıklı MobileNetV2; son katman 7 sınıfa
göre değiştirildi ve ağın tamamı ince ayarlandı. SVM ile aynı kesitler ve aynı ayrım.

| Ayar | Değer |
|---|---|
| Giriş | 64x64 kesit → 128x128 (bilineer büyütme), ImageNet normalizasyonu |
| Batch / epok | 64 / 15 |
| Karışık hassasiyet | `torch.autocast` (float16) + `GradScaler` |
| Optimizasyon | AdamW, en yüksek lr 1e-3, OneCycle (%10 ısınma + kosinüs), weight decay 1e-4 |
| Veri çoğaltma | rastgele yatay/dikey çevirme ve transpoz (8 yön), parlaklık/kontrast ±%15 |
| Veri yükleme | 48.770 kesitin hepsi uint8 olarak GPU'da (~600 MB); DataLoader yok |
| Donanım | RTX 4060 Laptop, tepe VRAM 1,7 GB, toplam eğitim 1.057 sn |

En iyi epok doğrulama accuracy'sine göre seçildi: **epok 14**
(`outputs/models/mobilenetv2_en_iyi.pt`).

![CNN eğitim eğrileri](figures/cnn_egitim_egrileri.png)

Eğitim ve doğrulama eğrileri birlikte iniyor; son epoklarda doğrulama kaybı ~0,056'da sabitleniyor.
Eğitim doğruluğu (0,995) ile doğrulama doğruluğu (0,985) arasındaki fark küçük, belirgin bir aşırı
öğrenme yok.

**Doğrulama sonuçları** (9.908 kesit): accuracy **0,985**, makro F1 **0,986**

| Sınıf | Precision | Recall | F1 |
|---|---:|---:|---:|
| capped | 0,994 | 0,994 | 0,994 |
| eggs | 0,991 | 0,961 | 0,976 |
| larves | 0,989 | 0,979 | 0,984 |
| honey | 0,993 | 0,994 | 0,993 |
| nectar | 0,992 | 0,985 | 0,988 |
| pollen | 0,989 | 0,990 | 0,990 |
| other | 0,965 | 0,985 | 0,975 |

![CNN karışıklık matrisi](figures/karisiklik_cnn.png)

En büyük karışıklık yine yumurta → other, ama yalnızca %3,3 (SVM'de %33,5).

---

## 6. Klasik yöntem ve CNN karşılaştırması

Aynı kesitler, aynı ayrım, aynı metrik kodu. Test sütunları, hücre merkezleri `labels_test.csv`'den
alınarak 13 test görüntüsünde ölçüldü (tespit hatası yok, yalnızca sınıflandırma).

| Metrik | SVM doğrulama | CNN doğrulama | SVM test | CNN test |
|---|---:|---:|---:|---:|
| Accuracy | 0,848 | **0,985** | 0,738 | **0,894** |
| Makro F1 | 0,843 | **0,986** | 0,674 | **0,881** |
| F1 capped | 0,976 | 0,994 | 0,969 | 0,986 |
| F1 eggs | 0,562 | 0,976 | 0,305 | 0,847 |
| F1 larves | 0,826 | 0,984 | 0,485 | 0,846 |
| F1 honey | 0,956 | 0,993 | **0,844** | 0,803 |
| F1 nectar | 0,877 | 0,988 | 0,657 | 0,885 |
| F1 pollen | 0,917 | 0,990 | 0,690 | 0,905 |
| F1 other | 0,788 | 0,975 | 0,768 | 0,895 |
| Eğitim süresi | 139 sn tam eğitim, CPU (+110 sn öznitelik, 337 sn ızgara) | 1.057 sn, GPU (15 epok) | | |

![SVM ve CNN karşılaştırması](figures/karsilastirma_f1.png)

Test karışıklık matrisleri: [SVM](figures/karisiklik_test_svm.png) · [CNN](figures/karisiklik_test_cnn.png)

**Yorum**
- **CNN doğrulamada her sınıfta üstün.** Fark en çok yumurtada (+0,41), sonra other (+0,19) ve
  larvada (+0,16). Bu üç sınıf "hücre dibinde küçük beyaz nesne var mı, şekli ne?" sorusuyla ayrılıyor.
  Histogram tabanlı öznitelikler bu yerel şekil bilgisini taşımıyor, evrişim filtreleri ise taşıyor.
  Kapaklı hücrelerde (capped, honey) iki yöntem de çok iyi; burada renk ve doku yeterli.
- **Testte iki model de düşüyor.** Olası nedenler: 10 test görüntüsü eğitimde olmayan bir seriden
  geliyor (DSC_08xx, kırpılmış; farklı çekim koşulları), ve testte belirsiz olanlar dahil her hücre
  etiketli, eğitim etiketleri ise seçilmiş hücreler. SVM daha çok etkileniyor: yumurtaların %58'ini,
  larvaların %35'ini "other" sanıyor. CNN'de bu oranlar %17 ve %19.
- **Testte SVM'in önde olduğu tek sınıf honey.** CNN testte toplam 1.194 "other" hücresini honey
  sanıyor; bunların 687'si, açık renkli boş hücrelerden oluşan DSC_0828'de. Bu da honey
  precision'ını düşürüyor.
- Doğrulama seti CNN'de en iyi epoğu seçmek için de kullanıldı; bu yüzden CNN'in doğrulama skoru çok
  az iyimser olabilir. Bağımsız test seti (0,894) bu etkiden arınmış ölçüdür.

---

## 7. Uçtan uca sistem ve sayım hatası

[petek_analiz.py](../src/petek_analiz.py) tek bir petek fotoğrafı alır: Hough ile hücreleri bulur,
her hücreden 64x64 kesit alıp en iyi modelle (doğrulama makro F1'ine göre: **CNN**) sınıflandırır,
hücreleri sınıf renkleriyle işaretler ve oranları yazdırır.

```
cd C:\Users\beyda\DeepBee
.venv\Scripts\python src\petek_analiz.py "test_images\DSC_0837.JPG"
```

Gruplar: **Yavru** = capped + eggs + larves · **Bal** = honey + nectar (nektar olgunlaşmamış baldır) ·
**Polen** = pollen · **Diğer** = other. Yüzdeler bulunan tüm hücrelere göredir.

![Uçtan uca analiz örneği](figures/analiz/DSC_0837.png)

**Sayım hatası** ([sayim_degerlendir.py](../src/sayim_degerlendir.py)): her sınıf için 13 test
görüntüsünde |tahmin edilen sayı − gerçek sayı| ortalaması (MAE, hücre/görüntü). İki senaryo:
uçtan uca (Hough + CNN) ve etiket konumlarıyla (yalnız CNN; tespit hatası yok).

| Sınıf | Uçtan uca | Etiket konumlarıyla | Uçtan uca, yalnız 11 rapor görüntüsü | Ortalama gerçek sayı |
|---|---:|---:|---:|---:|
| capped | 88,5 | 14,1 | 101,0 | 549,1 |
| eggs | 36,6 | 34,2 | 42,2 | 229,9 |
| larves | 68,1 | 64,5 | 58,6 | 348,3 |
| honey | 129,0 | 106,4 | 129,7 | 226,4 |
| nectar | 25,0 | 28,2 | 16,9 | 201,9 |
| pollen | 20,6 | 15,8 | 17,3 | 158,9 |
| other | 138,8 | 129,6 | 146,3 | 1.326,5 |
| **Toplam hücre** | **224,2** | 0 | 231,3 | 3.041,0 |

| Oran | Uçtan uca hata | Etiket konumlarıyla hata |
|---|---:|---:|
| Yavru % | 4,42 puan | 3,69 puan |
| Bal % | 4,50 puan | 4,42 puan |
| Polen % | 0,67 puan | 0,50 puan |

![Sayım MAE](figures/sayim_mae.png)

![Petek oranları](figures/oranlar.png)

**Yorum**
- **Hata nereden geliyor?** İki senaryoyu karşılaştırınca ayrılıyor. Capped'de hata büyük ölçüde
  tespitten geliyor (88,5 → 14,1; kapalı yavruların %16'sı bulunamıyor). Eggs, larves ve
  other'da iki senaryonun hatası yakın; hata çoğunlukla sınıflandırmadan.
- **Honey'de iki ters hata var**, bu yüzden iki senaryonun MAE'si yakın görünse de nedenleri farklı:
  - *Eksik sayım (tespitten):* ballı üç BEE_HOPE peteğinde uçtan uca sistem honey'i görüntü başına
    189–219 hücre eksik sayıyor. Etiket konumlarında bu görüntülerde hata yalnızca 16–46 hücre.
  - *Fazla sayım (sınıflandırmadan):* balı az olan ya da hiç olmayan DSC_08xx görüntülerinin 9'unda CNN bazı
    "other" hücrelerini honey sanıyor. En kötüsü DSC_0828: gerçek bal 0, ama 316 (uçtan uca) / 687
    (etiket konumları) hücre honey çıkıyor. Bal oranı grafiğindeki aykırı nokta budur; bal oranı
    hatasının uçtan uca %26'sı, etiket konumlarında %46'sı bu görüntüden geliyor.
- **Yavru oranı** kuluçka peteklerinde 4–10 puan düşük tahmin ediliyor (ör. DSC_0818 %60,3 → %52,2),
  çünkü testte yumurta ve larvaların bir kısmı "other" sanılıyor.
- **Polen oranı** çok isabetli (0,7 puan): polen hücreleri hem kolay bulunuyor (recall %98) hem kolay
  sınıflanıyor (test F1 0,905).
- Toplam hücre sayısında sistem ortalama %7 eksik sayıyor; bunun ana nedeni Hough'un kapalı bal ve
  açık renkli boş hücreleri kaçırması.

Tüm test görüntülerinin işaretli hali `figures/analiz/` altında; görüntü başına sayılar
`metrics/sayim_goruntu.csv` içinde.

---

## 8. Sınırlılıklar ve notlar

- **Doğrulama seti epok seçiminde kullanıldı** (CNN); doğrulama skoru az da olsa iyimser. Test seti
  bağımsız ölçüdür.
- **Hough parametreleri yalnızca 2 görüntüde ayarlandı** (proje kuralı). Ayar ve rapor F1'i yakın
  (0,920 / 0,896), yine de farklı fotoğraf koşulları için yeniden ayar gerekebilir.
- **Eşleşme ölçütü sıkı**: etiketteki yarıçap gerçek yarıçapın yarısı (~16 px). Gevşek ölçütle (~33 px)
  tespit F1'i 0,935.
- **Petek bölütleme yok**: çerçeve ve arka plandaki yanlış tespitler yalnızca komşu filtresiyle
  azaltılıyor.
- **Test dağılımı farklı**: eğitimde sınıflar dengeli seçilmiş, testte "other" %44; 10 test görüntüsü
  de eğitimde olmayan bir seriden. Düşüş özellikle yumurta ve larvada hissediliyor. Test benzeri
  görüntülerle eğitim veya daha güçlü renk çoğaltma bunu azaltabilir.
- **Donanım notu**: Bu sürücü ve cuDNN sürümünde `channels_last` ve `cudnn.benchmark` MobileNetV2'yi
  2 kat yavaşlattığı için kapalı. Batch 64'te karışık hassasiyet hız kazandırmadı (adım 88'e karşı
  74 ms); batch 256'da ise işlenen örnek sayısını ~2 kat artırıyordu. Kurala uyularak batch 64 + AMP
  kullanıldı.
- PROMPTLAR'daki beklentiyle uyumlu olarak **yumurta**, klasik yöntemin en zayıf sınıfı oldu (doğrulama
  F1 0,562, test 0,305).

---

## 9. Yeniden üretme

Sırayla, proje kökünden (kurulum için `requirements.txt`):

```
cd C:\Users\beyda\DeepBee
.venv\Scripts\python src\veri_incele.py            # veri özeti + sınıf dağılımı
.venv\Scripts\python src\etiket_ciz.py             # 3 örnek görüntüde etiketler
.venv\Scripts\python src\kesit_cikar.py            # 64x64 kesitler + ayrım (~1,5 dk)
.venv\Scripts\python src\hucre_tespit.py           # Hough ayarı + tespit değerlendirmesi (~4 dk)
.venv\Scripts\python src\klasik_siniflandirici.py  # öznitelik + SVM (~10 dk)
.venv\Scripts\python src\cnn_egit.py               # MobileNetV2 (~18 dk, GPU)
.venv\Scripts\python src\karsilastir.py            # SVM ve CNN tablosu + grafik
.venv\Scripts\python src\sayim_degerlendir.py      # uçtan uca sayım MAE + test sınıflandırması (~6 dk)
```

| Çıktı | Yer |
|---|---|
| Kesitler, ayrım | `patches/<sınıf>/`, `patches/kesitler.csv`, `ayrim.csv` |
| Modeller | `models/svm.joblib`, `models/mobilenetv2_en_iyi.pt` |
| Metrikler | `metrics/` (json ve csv) |
| Grafikler | `figures/` (tespit ve analiz görselleri alt klasörlerde) |
