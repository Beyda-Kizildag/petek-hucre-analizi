"""Rastgele 3 eğitim görüntüsünün üzerine etiketli hücre merkezlerini sınıf renkleriyle çizer.

Çalıştırma:  python src/etiket_ciz.py
Çıktı:       outputs/figures/etiket_ornek_1.png ... etiket_ornek_3.png

Sol panel görüntünün tamamını, sağ panel etiketlerin en yoğun olduğu bölgeyi
yakından gösterir (hücre boyutunda çemberlerle).
"""
import random

import cv2
import matplotlib

matplotlib.use("Agg")  # pencere açmadan doğrudan dosyaya çiz
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

import ortak as o

TOHUM = 42          # hep aynı 3 görüntü seçilsin diye sabit rastgelelik tohumu
ADET = 3            # çizilecek görüntü sayısı
YARICAP = 16        # hücre yarıçapı (piksel, orijinal çözünürlükte)
YARI_PENCERE = 400  # yakın plan penceresinin yarı kenarı (piksel)
# Renkli çizgilerin altına beyaz şerit: petek üzerinde her renk görünür kalsın
BEYAZ_KENAR = [patheffects.withStroke(linewidth=4, foreground="white")]


def yogun_bolge(xy, gen, yuk):
    """Etiketlerin en yoğun olduğu kare pencereyi (x0, y0, x1, y1) döndürür."""
    # Her etiket için, onu merkez alan pencereye düşen etiket sayısını bul
    uzaklik = np.abs(xy[:, None, :] - xy[None, :, :]).max(axis=2)
    cx, cy = xy[(uzaklik < YARI_PENCERE).sum(axis=1).argmax()]
    # Pencereyi görüntü sınırları içinde tut
    x0 = int(np.clip(cx - YARI_PENCERE, 0, gen - 2 * YARI_PENCERE))
    y0 = int(np.clip(cy - YARI_PENCERE, 0, yuk - 2 * YARI_PENCERE))
    return x0, y0, x0 + 2 * YARI_PENCERE, y0 + 2 * YARI_PENCERE


def ciz(ad, etiketler, yol):
    """Tek bir görüntüyü etiketleriyle birlikte çizip PNG olarak kaydeder."""
    bgr = cv2.imread(str(o.EGITIM_KLASOR / ad))
    if bgr is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {ad}")
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # OpenCV BGR okur, matplotlib RGB ister
    yuk, gen = img.shape[:2]
    x0, y0, x1, y1 = yogun_bolge(etiketler[["x", "y"]].to_numpy(), gen, yuk)

    fig, (sol, sag) = plt.subplots(
        1, 2, figsize=(16, 7), facecolor="#fcfcfb",
        gridspec_kw={"width_ratios": [gen / yuk, 1]},  # iki panel aynı yükseklikte olsun
    )
    # Sol: tüm görüntü. Hız için 4 kat küçült; extent sayesinde eksenler orijinal pikselde kalır
    kucuk = cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    sol.imshow(kucuk, extent=(0, gen, yuk, 0))
    sol.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False,
                            edgecolor="white", linewidth=1.5))
    # Sağ: en yoğun bölgenin tam çözünürlüklü kesiti
    sag.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))

    lejant = []
    for sinif in o.SINIFLAR:
        s = etiketler[etiketler.sinif == sinif]
        renk, isaret = o.RENKLER[sinif], o.ISARETLER[sinif]
        # Sol panel: hücre merkezleri (renk + şekil sınıfı gösterir)
        sol.scatter(s.x, s.y, s=30, marker=isaret, color=renk,
                    edgecolors="white", linewidths=0.6)
        # Sağ panel: pencere içindeki hücreler, gerçek hücre boyutunda çember + merkez
        ic = s[s.x.between(x0, x1) & s.y.between(y0, y1)]
        for x, y in zip(ic.x, ic.y):
            sag.add_patch(Circle((x, y), YARICAP, fill=False, edgecolor=renk,
                                 linewidth=2, path_effects=BEYAZ_KENAR))
        sag.scatter(ic.x, ic.y, s=30, marker=isaret, color=renk,
                    edgecolors="white", linewidths=0.6)
        lejant.append(Line2D([], [], linestyle="none", marker=isaret, markersize=9,
                             markerfacecolor=renk, markeredgecolor="white",
                             label=f"{sinif} ({len(s)})"))

    sag.set_xlim(x0, x1)
    sag.set_ylim(y1, y0)
    sol.set_title(f"{ad}  —  {len(etiketler)} etiketli hücre", fontsize=11, loc="left")
    sag.set_title(f"Yakın plan (beyaz çerçeve), çember yarıçapı {YARICAP} px",
                  fontsize=11, loc="left")
    for ax in (sol, sag):
        ax.tick_params(colors="#52514e", labelsize=8)
        ax.set_xlabel("x (piksel)", fontsize=9, color="#52514e")
    sol.set_ylabel("y (piksel)", fontsize=9, color="#52514e")
    fig.legend(handles=lejant, loc="lower center", ncol=len(lejant), frameon=False,
               fontsize=10, title="Sınıf (bu görüntüdeki hücre sayısı)", title_fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 1))  # altta lejant için yer bırak
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main():
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    etiketler = o.egitim_etiketleri()  # yalnızca seçili 600 görüntünün etiketleri
    adlar = sorted(etiketler.goruntu.unique())
    secilen = random.Random(TOHUM).sample(adlar, ADET)

    o.SEKIL_KLASOR.mkdir(parents=True, exist_ok=True)
    for i, ad in enumerate(secilen, 1):
        e = etiketler[etiketler.goruntu == ad]
        yol = o.SEKIL_KLASOR / f"etiket_ornek_{i}.png"
        ciz(ad, e, yol)
        print(f"{yol.name}: {ad} | {len(e)} hücre | {e.sinif.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
