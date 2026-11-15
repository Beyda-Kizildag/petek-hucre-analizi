"""Aşama 4: Klasik sınıflandırıcı (renk + doku öznitelikleri + SVM).

Her 64x64 kesitten 130 öznitelik çıkarılır:
- Renk (84): HSV ve Lab histogramları + kanal ortalaması/std'si. Hücrenin iç kısmına
  odaklanmak için yalnızca kesit ortasındaki daire (yarıçap 26 px) kullanılır.
- Doku (46): LBP histogramları (P=8,R=1 ve P=16,R=2, "uniform") + GLCM özellikleri.
Model: StandardScaler + RBF çekirdekli SVM. C ve gamma, eğitim setinden alınan 12.000 kesitlik
alt örnekte görüntü bazlı 3 katlı çapraz doğrulamayla seçilir; doğrulama seti seçimde kullanılmaz.

Çıktılar: outputs/features/oznitelikler.npy, outputs/models/svm.joblib,
          outputs/metrics/svm_dogrulama.json, outputs/figures/karisiklik_svm.png
Çalıştırma:  python src/klasik_siniflandirici.py
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import joblib
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import ortak as o

TOHUM = 42
ALT_ORNEK = 12000  # ızgara araması için eğitimden alınan kesit sayısı (tam SVM eğitimi yavaş)
# İlk denemede en iyi sonuç ızgaranın köşesine düştü (C=100, gamma=0.002); ızgara her yöne genişletildi
IZGARA = {"svc__C": [1, 10, 100, 1000], "svc__gamma": [0.0005, 0.002, 0.008, 0.03]}
SUREC = 8
OZNITELIK_YOLU = o.CIKTI / "features" / "oznitelikler.npy"

# Hücrenin iç kısmı: kesit merkezli 26 px yarıçaplı daire (köşelerdeki duvar ve komşu hücreler dışarıda)
_yy, _xx = np.mgrid[:o.KESIT, :o.KESIT]
MASKE = (_yy - o.KESIT / 2 + 0.5) ** 2 + (_xx - o.KESIT / 2 + 0.5) ** 2 < 26 ** 2
GLCM_ACILAR = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_OZELLIKLER = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]


def hist(kanal, kutu, aralik):
    """Maske içindeki piksellerin normalize histogramı (toplamı 1)."""
    h, _ = np.histogram(kanal[MASKE], bins=kutu, range=aralik)
    return h / MASKE.sum()


def oznitelik_cikar(rgb):
    """Bir RGB kesitten 130 boyutlu öznitelik vektörü üretir."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)  # H: 0-179, S ve V: 0-255
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)  # L, a, b: 0-255 (a ve b 128 merkezli)
    gri = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # 1) Renk histogramları: 16+8+8 (HSV) + 8+16+16 (Lab) = 72
    renk = [hist(hsv[..., 0], 16, (0, 180)), hist(hsv[..., 1], 8, (0, 256)), hist(hsv[..., 2], 8, (0, 256)),
            hist(lab[..., 0], 8, (0, 256)), hist(lab[..., 1], 16, (0, 256)), hist(lab[..., 2], 16, (0, 256))]
    # 2) Renk momentleri: 6 kanalın ortalaması ve std'si = 12
    pikseller = np.concatenate([hsv[MASKE], lab[MASKE]], axis=1).astype(np.float32) / 255
    moment = [pikseller.mean(axis=0), pikseller.std(axis=0)]
    # 3) LBP: her piksel komşularıyla karşılaştırılıp bir desen koduna çevrilir; kod histogramı = 10+18
    lbp = [hist(local_binary_pattern(gri, P, R, method="uniform"), P + 2, (0, P + 2))
           for P, R in ((8, 1), (16, 2))]
    # 4) GLCM: 32 gri düzeyde eş-oluşum matrisi; 3 mesafe, 4 yönün ortalaması; 6 özellik x 3 = 18
    glcm = graycomatrix(gri // 8, distances=[1, 2, 4], angles=GLCM_ACILAR, levels=32,
                        symmetric=True, normed=True)
    doku = [graycoprops(glcm, oz).mean(axis=1) for oz in GLCM_OZELLIKLER]
    return np.concatenate(renk + moment + lbp + doku).astype(np.float32)


def oznitelik_matrisi(kesitler):
    """Bellekteki kesit dizisi [N,64,64,3] için öznitelik matrisi [N,130] (tek süreç)."""
    return np.stack([oznitelik_cikar(np.ascontiguousarray(k)) for k in kesitler])


def paralel_oznitelik(kesitler, surec=SUREC):
    """Büyük kesit dizileri için öznitelikleri 'surec' süreçte parça parça hesaplar."""
    with ProcessPoolExecutor(surec) as havuz:
        return np.concatenate(list(havuz.map(oznitelik_matrisi, np.array_split(kesitler, surec * 4))))


def paralel_tahmin(model, F, surec=SUREC):
    """SVM tahminini 'surec' parçaya bölüp paralel yapar (tahmin tek çekirdekte yavaştır)."""
    parcalar = joblib.Parallel(n_jobs=surec)(joblib.delayed(model.predict)(p) for p in np.array_split(F, surec))
    return np.concatenate(parcalar)


def _parca(aralik):
    """Paralel iş: kesit dizisinin bir dilimini diskten okuyup özniteliklerini döndürür."""
    _, X, _ = o.kesit_verisi()
    return oznitelik_matrisi(X[aralik[0]:aralik[1]])


def tum_oznitelikler():
    """Tüm kesitlerin özniteliklerini hesaplar (8 süreç) ve diske yazar; varsa diskten okur."""
    n = len(o.kesit_verisi()[0])
    if OZNITELIK_YOLU.exists():
        F = np.load(OZNITELIK_YOLU)
        if len(F) == n:  # kesitler yeniden çıkarılmadıysa önbelleği kullan
            return F
    sinir = np.linspace(0, n, SUREC * 4 + 1).astype(int)
    with ProcessPoolExecutor(SUREC) as havuz:
        F = np.concatenate(list(havuz.map(_parca, zip(sinir[:-1], sinir[1:]))))
    OZNITELIK_YOLU.parent.mkdir(parents=True, exist_ok=True)
    np.save(OZNITELIK_YOLU, F)
    return F


def main():
    t0 = time.time()
    df, _, y = o.kesit_verisi()
    F = tum_oznitelikler()
    egt = (df.ayrim == "egitim").to_numpy()
    dog = ~egt
    print(f"Öznitelik matrisi: {F.shape} ({time.time() - t0:.0f} sn)")

    # 1) Izgara araması: eğitimden alt örnek, görüntü bazlı 3 katlı çapraz doğrulama
    t = time.time()
    alt = np.random.default_rng(TOHUM).choice(np.flatnonzero(egt), ALT_ORNEK, replace=False)
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", cache_size=2000))
    arama = GridSearchCV(model, IZGARA, cv=GroupKFold(n_splits=3), scoring="accuracy", n_jobs=SUREC)
    arama.fit(F[alt], y[alt], groups=df.goruntu.to_numpy()[alt])
    cv = pd.DataFrame(arama.cv_results_)[["param_svc__C", "param_svc__gamma", "mean_test_score", "std_test_score"]]
    print(f"\nIzgara araması ({time.time() - t:.0f} sn), çapraz doğrulama accuracy:")
    print(cv.sort_values("mean_test_score", ascending=False).round(4).to_string(index=False))
    print("En iyi:", arama.best_params_)

    # 2) En iyi parametrelerle tüm eğitim setinde eğit
    t = time.time()
    model.set_params(**arama.best_params_)
    model.fit(F[egt], y[egt])
    egitim_sn = time.time() - t
    print(f"\nTam eğitim: {egt.sum()} kesit, {egitim_sn:.0f} sn, destek vektörü: {model[-1].n_support_.sum()}")

    # 3) Doğrulama setinde değerlendir
    tahmin = model.predict(F[dog])
    m = o.siniflandirma_metrikleri(y[dog], tahmin)
    m.update(model="SVM (RBF)", en_iyi_parametreler=arama.best_params_, cv_accuracy=float(arama.best_score_),
             egitim_suresi_sn=round(egitim_sn, 1), oznitelik_sayisi=int(F.shape[1]))
    o.METRIK_KLASOR.mkdir(parents=True, exist_ok=True)
    o.MODEL_KLASOR.mkdir(parents=True, exist_ok=True)
    (o.METRIK_KLASOR / "svm_dogrulama.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    joblib.dump(model, o.MODEL_KLASOR / "svm.joblib")
    o.karisiklik_ciz(m["karisiklik"], f"SVM: doğrulama seti  |  accuracy {m['accuracy']:.3f}, "
                     f"makro F1 {m['macro_f1']:.3f}", o.SEKIL_KLASOR / "karisiklik_svm.png")

    print(f"\nDoğrulama ({dog.sum()} kesit): accuracy {m['accuracy']:.4f}, makro F1 {m['macro_f1']:.4f}")
    print(pd.DataFrame(m["sinif"]).T.round(3).to_string())
    print(f"\nToplam süre: {time.time() - t0:.0f} sn. Kaydedildi: outputs/models/svm.joblib, "
          "outputs/metrics/svm_dogrulama.json, outputs/figures/karisiklik_svm.png")


if __name__ == "__main__":
    main()
