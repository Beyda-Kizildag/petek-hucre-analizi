# Claude Code Promptları – Arı Peteği Projesi

Her aşamayı ayrı konuşmada yap: bitince `/clear`, sonra sıradaki prompt.
Her aşamanın sonunda: "Bu aşamada yazdığın kodu bana adım adım açıkla."

## 1. Kurulum ve veriyi tanıma
Python ortamını kur: opencv, scikit-image, scikit-learn, pandas, matplotlib ve PyTorch + torchvision'ı CUDA desteğiyle kur. torch.cuda.is_available() ile RTX 4060'ı gördüğünü doğrula; görmüyorsa önce bunu düzelt. Sonra veriyi incele: kaç görüntü var, sınıf dağılımı ne, görüntü boyutları ne. Rastgele 3 eğitim görüntüsünün üzerine etiketli hücre merkezlerini sınıf renkleriyle çizip outputs/figures altına kaydet. Önce planını söyle, sonra yap.

## 2. Hücre kesitlerini çıkarma
labels_train.csv'deki her hücre merkezinden 64x64 kesit al ve outputs/patches/<sınıf>/ altına kaydet. dontcare sınıfını "other" olarak adlandır. Sadece labeled_urls.csv'deki 600 görüntüyü kullan. Görüntü bazında %80 eğitim, %20 doğrulama ayrımı yap ve bunu bir csv'ye yaz. Her sınıftan örnek kesitleri gösteren bir ızgara görseli üret.

## 3. Klasik hücre tespiti
Test görüntülerinde hücreleri klasik yöntemle bul: gri tonlama, CLAHE, Gauss bulanıklığı, ardından HoughCircles. Görüntüler çok büyük, gerekirse küçültüp koordinatları geri ölçekle. labels_test.csv ile karşılaştırarak precision, recall ve F1 hesapla (merkez mesafesi yarıçaptan küçükse eşleşme say). HoughCircles parametrelerini 2 test görüntüsünde ayarla, kalan 11 görüntüde raporla. Tespitleri görüntü üzerine çizip kaydet.

## 4. Klasik sınıflandırıcı
Her kesitten öznitelik çıkar: HSV ve Lab renk histogramları, LBP doku histogramı, GLCM özellikleri. Bunlarla SVM eğit (gerekirse basit grid search). Doğrulama setinde accuracy, sınıf bazında F1 ve karışıklık matrisini hesapla, matrisi PNG olarak kaydet.

## 5. CNN sınıflandırıcı
Aynı kesitler ve aynı eğitim/doğrulama ayrımıyla MobileNetV2'yi transfer öğrenmeyle RTX 4060 üzerinde eğit (kesitleri 128x128'e büyüt, batch 64, karışık hassasiyet). Eğitim ve doğrulama kaybı/doğruluğu grafiğini kaydet, en iyi modeli outputs/models altına kaydet. Aynı metrikleri hesapla ve klasik yöntemle yan yana bir karşılaştırma tablosu ve grafiği üret.

## 6. Uçtan uca sistem ve sonuçlar
Tek bir petek fotoğrafı alan bir betik yaz: hücreleri bulsun, en iyi modelle sınıflandırsın, hücreleri sınıf renkleriyle işaretlesin ve yavru, bal, polen yüzdelerini yazdırsın. 13 test görüntüsünde sınıf bazında sayım hatasını (MAE) hesapla. Son olarak tüm sonuçları tablolar ve grafiklerle özetleyen bir outputs/SONUCLAR.md yaz.

## 7. Sunum hazırlığı
Projedeki her adımı bir öğrenciye anlatır gibi açıkla. Hocanın sorabileceği 10 soruyu ve cevaplarını yaz (neden CLAHE, Hough nasıl çalışır, neden klasik yöntem şu sınıfta zayıf kaldı gibi).

## İpuçları
- Hata çıkarsa hatayı aynen yapıştır ve "düzelt" de.
- Rakamlar iyi görünse bile kaydedilen görsellere bak.
- Yumurta sınıfı büyük ihtimalle en düşük skoru alır; bu normal, raporda bulgu olarak yaz.
- Eğitim sırasında şarj aleti takılı olsun.
