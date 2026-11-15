# Proje: Arı Peteği Hücre Tespiti ve Sınıflandırma

Sayısal Görüntü İşleme dersi projesi. Amaç basit, anlaşılır ve çalışan bir sistem; gereksiz karmaşıklık yok.

## Hedef
1. Petek fotoğrafındaki hücreleri bul (CLAHE + Hough çember dönüşümü).
2. Her hücreyi sınıflandır: capped (kapalı yavru), eggs, larves, honey, nectar, pollen, other.
3. İki yöntemi karşılaştır: klasik (renk + doku öznitelikleri + SVM) ve CNN (MobileNetV2, transfer öğrenme).
4. Petek için sınıf oranlarını (yavru / bal / polen %) raporla.

## Veri (bu klasörde)
- `train_images/` : 600 seçili eğitim görüntüsü (+ ilk denemeden kalan ~11 fazla görüntü; `labeled_urls.csv` dışındakileri yok say). Görüntüler büyük (~12 MB, yüksek çözünürlük).
- `test_images/` : 13 test görüntüsü (alt klasörde olabilir, özyinelemeli ara).
- `labels_train.csv` : başlıksız; sütunlar `id, x, y, class_name, image_name`. Sınıf adları: capped, eggs, larves, honey, nectar, pollen, dontcare (dontcare = other).
- `labels_test.csv` : başlıklı; `id, x, y, radius, class, class name, image name`. Test görüntülerindeki TÜM hücreler etiketli → tespit değerlendirmesi burada yapılır.
- `labeled_urls.csv` : kullanılacak 600 eğitim görüntüsünün listesi.
- Hücre ölçeği: `labels_test.csv`'deki radius 15–18 px, ama komşu etiketler arası ölçülen mesafe ~66–69 px (eğitim ve test aynı ölçekte) → gerçek hücre yarıçapı ~33 px; radius sütunu bunun yaklaşık yarısı. Hough yarıçap aralığı gerçek ölçeğe göre ayarlı; tespit eşleşme ölçütünde yine etiketteki radius kullanılır. 64x64 kesit ≈ tek hücre.

## Kurallar
- Python, OpenCV, scikit-image, scikit-learn, PyTorch. Windows bilgisayar.
- Ham veriyi (`train_images`, `test_images`, csv'ler) asla değiştirme veya silme. Üretilen her şey `outputs/` altına.
- Kod `src/` altında, kısa ve yorumlu (Türkçe yorum). Deneyler için `notebooks/`.
- Eğitim/doğrulama ayrımını GÖRÜNTÜ bazında yap (aynı görüntünün hücreleri iki tarafa düşmesin).
- Klasik ve CNN aynı hücre kesitleri ve aynı ayrımla değerlendirilsin.
- Metrikler: tespit için precision/recall/F1 (merkez mesafesi < yarıçap ise eşleşme); sınıflandırma için accuracy, sınıf bazında F1, karışıklık matrisi; sayım için görüntü başına MAE.
- Rapor için grafikleri `outputs/figures/` altına PNG olarak kaydet.

## Kaynak
Alves vd. (2020), Automatic detection and classification of honey bee comb cells using deep learning, Computers and Electronics in Agriculture 170, 105244. https://github.com/AvsThiago/DeepBee-source

## Donanım (her şey localde çalışacak, Colab yok)
- MSI Katana 17 B13V: Intel i7-13620H (10 çekirdek), 32 GB RAM, NVIDIA RTX 4060 Laptop (8 GB VRAM), Windows.
- PyTorch CUDA'lı sürüm kurulmalı; kurulumdan sonra `torch.cuda.is_available()` True dönmeli, dönmüyorsa önce bunu düzelt.
- CNN: MobileNetV2, giriş 128x128 veya 224x224, batch 64 civarı, karışık hassasiyet (torch.autocast) kullan. 8 GB VRAM'e sığacak şekilde ayarla.
- DataLoader: Windows'ta num_workers > 0 için kod `if __name__ == "__main__":` içinde olmalı; sorun çıkarsa num_workers=0.
- Büyük görüntüleri işlerken paralel işlem için en fazla 8 süreç kullan.

## Ortam ve ortak kod (kurulu, tekrar kurma)
- Sanal ortam proje kökünde: `.venv` (Python 3.13). Betikleri hep proje kökünden (`C:\Users\beyda\DeepBee`) `.venv\Scripts\python src\<betik>.py` ile çalıştır; sistem Python'unda PyTorch yok. Proje eskiden `C:\Users\beyda\datasets\DeepBee` altındaydı; orada artık hiçbir şey yok.
- Kurulu sürümler: torch 2.11.0+cu128, torchvision 0.26.0, opencv-python 5.0.0, scikit-image 0.26.0, scikit-learn 1.9.1, pandas 3.1.1, matplotlib 3.11.2. CUDA doğrulandı (RTX 4060 görünüyor). Kurulum adımları `requirements.txt` içinde.
- `src/ortak.py` ortak ayarları tutar: yollar (`KOK`, `EGITIM_KLASOR`, `TEST_KLASOR`, `SEKIL_KLASOR`), `SINIFLAR` (sabit sıra), `RENKLER`, `ISARETLER` ve csv okuyucular (`egitim_listesi`, `egitim_etiketleri`, `test_etiketleri`, `test_goruntuleri`). Yeni betikler bunları kullansın; sınıf sırası ve renkler her grafikte aynı kalsın.
- Okunan etiket tablolarında sütunlar: `id, x, y, sinif, goruntu` (testte ayrıca `yaricap, sinif_no`). `dontcare` okunurken `other` yapılır; `egitim_etiketleri()` varsayılan olarak yalnızca seçili 600 görüntüyü döndürür.
- Betik sırası: `veri_incele` → `etiket_ciz` → `kesit_cikar` → `hucre_tespit` → `klasik_siniflandirici` → `cnn_egit` → `karsilastir` → `sayim_degerlendir`; tek fotoğraf için `petek_analiz.py <görüntü>`. Özet rapor `outputs/SONUCLAR.md`. `hucre_tespit.py --ayari-atla` ızgara aramasını atlayıp kayıtlı parametrelerle yalnızca değerlendirir; `sayim_degerlendir.py --sadece-grafik` grafikleri kayıtlı CSV'lerden yeniden çizer.
- Performans notları: CNN'de `channels_last` ve `cudnn.benchmark` kapalı (bu sürücü/cuDNN'de MobileNetV2'yi 2 kat yavaşlatıyor, ilk adımı ~2 dk uzatıyor). Batch 64'te AMP hız kazandırmıyor ama kuralı gereği açık. Ağır CPU işlerini (SVM, öznitelik çıkarımı) CNN eğitimiyle aynı anda çalıştırma; ikisi de belirgin yavaşlıyor.
- Veri notları: eğitim görüntülerinin hepsi 6000x4000, EXIF döndürmesi yok. Eğitim etiketleri seyrek (görüntü başına ortanca 64 hücre). Test görüntülerinin boyutları farklı (2'si 6000x4000, 11'i kırpılmış); `test_images/__MACOSX` yok sayılır.
