"""Ortak ayarlar: yollar, sınıf adları, sınıf renkleri ve csv okuma yardımcıları.

Diğer bütün betikler bu dosyayı kullanır; böylece sınıf sırası ve renkler
her grafikte aynı kalır.
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Proje kökü: bu dosya src/ altında olduğu için kök bir üst klasördür.
# Yollar buna göre kurulduğundan proje klasörü taşınsa da kod çalışır.
KOK = Path(__file__).resolve().parent.parent
EGITIM_KLASOR = KOK / "train_images"
TEST_KLASOR = KOK / "test_images"
CIKTI = KOK / "outputs"
SEKIL_KLASOR = CIKTI / "figures"
KESIT_KLASOR = CIKTI / "patches"
MODEL_KLASOR = CIKTI / "models"
METRIK_KLASOR = CIKTI / "metrics"

# Ölçek: hücre merkezleri arası mesafe hem eğitimde hem testte ~66-69 piksel
# (komşu etiketler arası mesafeden ölçüldü). Yani gerçek hücre yarıçapı ~33 px;
# labels_test.csv'deki "radius" (15-18) bunun yaklaşık yarısıdır.
HUCRE_ARALIGI = 67
KESIT = 64  # kesit kenarı (px): 64 px ≈ bir hücre (iç kısım + biraz duvar)

# Sınıflar (csv'deki "dontcare" -> "other"). Sıra sabit.
SINIFLAR = ["capped", "eggs", "larves", "honey", "nectar", "pollen", "other"]

# Sınıf renkleri: renk körlüğü ayrımı doğrulanmış, sabit sıralı palet.
RENKLER = {
    "capped": "#2a78d6",  # mavi
    "eggs": "#eb6834",    # turuncu
    "larves": "#1baf7a",  # su yeşili
    "honey": "#eda100",   # sarı
    "nectar": "#e87ba4",  # pembe
    "pollen": "#008300",  # yeşil
    "other": "#6250d6",   # mor
}

# Fotoğraf üzerinde 7 rengi ayırmak zor olabilir; şekil ikinci ayırt edicidir.
ISARETLER = {
    "capped": "o", "eggs": "s", "larves": "^", "honey": "D",
    "nectar": "v", "pollen": "P", "other": "X",
}


def egitim_listesi():
    """labeled_urls.csv'deki 600 eğitim görüntüsünün adlarını döndürür."""
    satirlar = (KOK / "labeled_urls.csv").read_text(encoding="utf-8-sig").splitlines()
    # Her satır "görüntü adı,https://..." biçiminde; adı url'den ayır
    return [s[: s.rfind(",https")] for s in satirlar if s.strip()]


def egitim_etiketleri(sadece_secili=True):
    """labels_train.csv'yi okur (başlıksız). sadece_secili=True ise 600 görüntüyle sınırlar."""
    df = pd.read_csv(
        KOK / "labels_train.csv", header=None,
        names=["id", "x", "y", "sinif", "goruntu"],
    )
    df["sinif"] = df["sinif"].replace("dontcare", "other")
    if sadece_secili:
        df = df[df["goruntu"].isin(egitim_listesi())]
    return df.reset_index(drop=True)


def test_etiketleri():
    """labels_test.csv'yi okur (başlıklı) ve sütunları sadeleştirir."""
    df = pd.read_csv(KOK / "labels_test.csv")
    df.columns = ["id", "x", "y", "yaricap", "sinif_no", "sinif", "goruntu"]
    df["sinif"] = df["sinif"].replace("dontcare", "other")
    return df


def kesit_al(img, x, y, boyut=KESIT):
    """(x, y) merkezli boyut x boyut kesit döndürür.
    Görüntü dışına taşan kısım en yakın kenar pikselleriyle doldurulur."""
    x, y, h = int(round(x)), int(round(y)), boyut // 2
    H, W = img.shape[:2]
    x0, y0, x1, y1 = x - h, y - h, x + h, y + h
    kesit = img[max(y0, 0):min(y1, H), max(x0, 0):min(x1, W)]
    if kesit.shape[:2] != (boyut, boyut):  # kenarda: eksik kısmı doldur
        dolgu = ((max(0, -y0), max(0, y1 - H)), (max(0, -x0), max(0, x1 - W)), (0, 0))
        kesit = np.pad(kesit, dolgu, mode="edge")
    return kesit


def kesit_verisi():
    """Aşama 2'de çıkarılan kesitleri yükler: (tablo, RGB dizi [N,64,64,3], sınıf numaraları)."""
    df = pd.read_csv(KESIT_KLASOR / "kesitler.csv")
    X = np.load(KESIT_KLASOR / "kesitler_64.npy", mmap_mode="r")  # belleğe kopyalamadan aç
    y = df.sinif.map({s: i for i, s in enumerate(SINIFLAR)}).to_numpy()
    return df, X, y


def siniflandirma_metrikleri(y_dogru, y_tahmin):
    """Accuracy, makro F1, sınıf bazında precision/recall/F1 ve karışıklık matrisi (sözlük olarak)."""
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
    etiket = list(range(len(SINIFLAR)))
    p, r, f, n = precision_recall_fscore_support(y_dogru, y_tahmin, labels=etiket, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_dogru, y_tahmin)),
        "macro_f1": float(f.mean()),
        "sinif": {s: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "destek": int(n[i])}
                  for i, s in enumerate(SINIFLAR)},
        "karisiklik": confusion_matrix(y_dogru, y_tahmin, labels=etiket).tolist(),
    }


def karisiklik_ciz(cm, baslik, yol):
    """Satır bazında normalize karışıklık matrisini (yüzde + adet) PNG olarak kaydeder.
    Satır = gerçek sınıf, sütun = tahmin; köşegen her sınıfın recall değeridir."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cm = np.asarray(cm)
    oran = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    mavi = LinearSegmentedColormap.from_list(  # tek renk tonu: açık = az, koyu = çok
        "mavi", ["#fcfcfb", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(7.4, 6.6), facecolor="#fcfcfb")
    ax.imshow(oran, cmap=mavi, vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            ax.text(j, i, f"%{100 * oran[i, j]:.0f}\n{cm[i, j]}", ha="center", va="center", fontsize=8.5,
                    color="white" if oran[i, j] > 0.5 else "#0b0b0b")
    ax.set_xticks(range(len(SINIFLAR)), SINIFLAR, rotation=30, ha="right")
    ax.set_yticks(range(len(SINIFLAR)), SINIFLAR)
    ax.set_xlabel("Tahmin edilen sınıf", color="#52514e")
    ax.set_ylabel("Gerçek sınıf", color="#52514e")
    ax.set_title(baslik, fontsize=11, loc="left")
    ax.tick_params(length=0, colors="#52514e")
    for kenar in ax.spines.values():
        kenar.set_visible(False)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def test_goruntuleri():
    """test_images altındaki görüntüleri özyinelemeli bulur (macOS artıkları hariç)."""
    return sorted(
        p for p in TEST_KLASOR.rglob("*")
        if p.suffix.lower() in (".jpg", ".jpeg")
        and "__MACOSX" not in p.parts and not p.name.startswith("._")
    )
