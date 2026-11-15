"""Aşama 6: Uçtan uca petek analizi.

Bir petek fotoğrafında:
  1) hücreleri Hough ile bulur (Aşama 3'te ayarlanan parametreler),
  2) her hücreden 64x64 kesit alıp en iyi modelle sınıflandırır
     (doğrulama makro F1'i yüksek olan: CNN veya SVM),
  3) hücreleri sınıf renkleriyle işaretleyip görseli kaydeder,
  4) sınıf sayılarını ve yavru / bal / polen yüzdelerini yazdırır.

Gruplar: Yavru = capped + eggs + larves | Bal = honey + nectar (nektar olgunlaşmamış baldır)
         Polen = pollen | Diğer = other (boş hücre vb.). Yüzdeler bulunan tüm hücrelere göredir.

Kullanım:  python src/petek_analiz.py "test_images/DSC_0818.JPG"
           python src/petek_analiz.py <görüntü> --model svm --cikti outputs/figures/analiz/ornek.png
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle

import hucre_tespit as ht
import ortak as o

GRUPLAR = {"Yavru": ["capped", "eggs", "larves"], "Bal": ["honey", "nectar"],
           "Polen": ["pollen"], "Diğer": ["other"]}


def en_iyi_model_adi():
    """Doğrulama setinde makro F1'i yüksek olan modeli döndürür: 'cnn' ya da 'svm'."""
    f1 = {}
    for ad in ("svm", "cnn"):
        yol = o.METRIK_KLASOR / f"{ad}_dogrulama.json"
        if yol.exists():
            f1[ad] = json.loads(yol.read_text(encoding="utf-8"))["macro_f1"]
    if not f1:
        raise SystemExit("Eğitilmiş model yok: önce klasik_siniflandirici.py / cnn_egit.py çalıştır")
    return max(f1, key=f1.get)


class Siniflandirici:
    """64x64 RGB kesit dizisini [N,64,64,3] sınıf numaralarına çevirir (CNN ya da SVM)."""

    def __init__(self, ad):
        self.ad = ad
        if ad == "cnn":
            import torch

            import cnn_egit
            self.torch, self.cnn = torch, cnn_egit
            self.model = cnn_egit.model_yukle()
        else:
            import joblib

            import klasik_siniflandirici
            self.model = joblib.load(o.MODEL_KLASOR / "svm.joblib")
            self.oznitelik = klasik_siniflandirici.oznitelik_matrisi

    def __call__(self, kesitler):
        if len(kesitler) == 0:
            return np.empty(0, int)
        if self.ad == "cnn":
            X = self.torch.from_numpy(np.ascontiguousarray(kesitler)).cuda()
            return self.cnn.tahmin_et(self.model, X).argmax(1).cpu().numpy()
        return self.model.predict(self.oznitelik(kesitler))


def kesitleri_al(bgr, xy):
    """Verilen merkezlerden 64x64 RGB kesit dizisi çıkarır (eğitimdeki kesitlerle aynı yöntem)."""
    if len(xy) == 0:
        return np.empty((0, o.KESIT, o.KESIT, 3), np.uint8)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.stack([o.kesit_al(rgb, x, y) for x, y in xy])


def ozetle(siniflar):
    """Sınıf numaralarından sınıf sayıları (Series) ve grup yüzdeleri (dict)."""
    sayi = pd.Series(np.bincount(siniflar, minlength=len(o.SINIFLAR)), index=o.SINIFLAR)
    toplam = max(int(sayi.sum()), 1)
    return sayi, {g: 100 * sayi[s].sum() / toplam for g, s in GRUPLAR.items()}


def analiz_et(bgr, siniflandirici, parametre):
    """Tespit + sınıflandırma. Dönüş: (x, y, r) dizisi ve her hücrenin sınıf numarası."""
    xyr = ht.hucreleri_bul(bgr, parametre)
    return xyr, siniflandirici(kesitleri_al(bgr, xyr[:, :2]))


def analiz_ciz(bgr, xyr, siniflar, baslik, yol, yari=400):
    """Sol: tüm petek, hücreler sınıf renginde. Sağ: ortadaki 800x800 bölge, çemberlerle."""
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    cx, cy = (np.median(xyr[:, :2], axis=0) if len(xyr) else (W / 2, H / 2))
    x0, y0 = int(np.clip(cx - yari, 0, W - 2 * yari)), int(np.clip(cy - yari, 0, H - 2 * yari))
    x1, y1 = x0 + 2 * yari, y0 + 2 * yari

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, (sol, sag) = plt.subplots(1, 2, figsize=(16, 6.8), facecolor="#fcfcfb",
                                   gridspec_kw={"width_ratios": [W / H, 1]})
    sol.imshow(cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), extent=(0, W, H, 0))
    sag.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    sol.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white", linewidth=1.5))
    lejant = []
    for k, sinif in enumerate(o.SINIFLAR):
        s = xyr[siniflar == k]
        renk, isaret = o.RENKLER[sinif], o.ISARETLER[sinif]
        sol.scatter(s[:, 0], s[:, 1], s=6, marker=isaret, color=renk, linewidths=0)
        ic = s[(s[:, 0] > x0) & (s[:, 0] < x1) & (s[:, 1] > y0) & (s[:, 1] < y1)]
        for x, y, r in ic:
            sag.add_patch(Circle((x, y), r, fill=False, edgecolor=renk, linewidth=2))
        sag.scatter(ic[:, 0], ic[:, 1], s=36, marker=isaret, color=renk, edgecolors="white", linewidths=0.6)
        lejant.append(Line2D([], [], linestyle="none", marker=isaret, markersize=9, markerfacecolor=renk,
                             markeredgecolor="white", label=f"{sinif} ({len(s)})"))
    sag.set_xlim(x0, x1)
    sag.set_ylim(y1, y0)
    sol.set_title(baslik, fontsize=11, loc="left")
    sag.set_title("Yakın plan (beyaz çerçeve)", fontsize=11, loc="left")
    for ax in (sol, sag):
        ax.tick_params(colors="#52514e", labelsize=8)
    fig.legend(handles=lejant, loc="lower center", ncol=len(lejant), frameon=False, fontsize=10,
               title="Sınıf (bulunan hücre sayısı)", title_fontsize=9)
    fig.tight_layout(rect=(0, 0.08, 1, 0.97))
    fig.savefig(yol, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Petek fotoğrafında hücre tespiti + sınıflandırma")
    ap.add_argument("goruntu", help="petek fotoğrafının yolu")
    ap.add_argument("--model", choices=["en_iyi", "cnn", "svm"], default="en_iyi")
    ap.add_argument("--cikti", help="işaretli görsel (varsayılan: outputs/figures/analiz/<ad>.png)")
    a = ap.parse_args()

    yol = Path(a.goruntu)
    bgr = cv2.imread(str(yol))
    if bgr is None:
        raise SystemExit(f"Görüntü okunamadı: {yol}")
    model_adi = en_iyi_model_adi() if a.model == "en_iyi" else a.model
    t = time.time()
    xyr, siniflar = analiz_et(bgr, Siniflandirici(model_adi), ht.parametreleri_yukle())
    sayi, yuzde = ozetle(siniflar)

    print(f"Görüntü: {yol.name}  |  model: {model_adi.upper()}  |  bulunan hücre: {len(xyr)}  "
          f"|  süre: {time.time() - t:.1f} sn")
    print("\nSınıf sayıları:")
    for s in o.SINIFLAR:
        print(f"  {s:<7} {sayi[s]:>5}  (%{100 * sayi[s] / max(len(xyr), 1):5.1f})")
    print("\nPetek oranları:")
    for g, s in GRUPLAR.items():
        print(f"  {g:<6} %{yuzde[g]:5.1f}   ({' + '.join(s)})")

    cikti = Path(a.cikti) if a.cikti else o.SEKIL_KLASOR / "analiz" / f"{yol.stem}.png"
    cikti.parent.mkdir(parents=True, exist_ok=True)
    baslik = (f"{yol.name}  |  {model_adi.upper()}  |  " +
              "  ".join(f"{g} %{yuzde[g]:.1f}" for g in ("Yavru", "Bal", "Polen")))
    analiz_ciz(bgr, xyr, siniflar, baslik, cikti)
    print(f"\nİşaretli görsel: {cikti}")


if __name__ == "__main__":
    main()
