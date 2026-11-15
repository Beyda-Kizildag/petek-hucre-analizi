"""Aşama 3: Klasik hücre tespiti (gri ton + CLAHE + Gauss bulanıklığı + HoughCircles).

- Parametreler 2 test görüntüsünde ızgara aramasıyla ayarlanır, kalan 11 görüntüde raporlanır.
- Eşleşme: tespit merkezi ile etiket merkezi arasındaki mesafe < etiketteki yarıçap ise
  (bire bir, en yakın çiftler önce). Precision, recall, F1 görüntü bazında ve toplamda.
- Çıktılar: outputs/metrics/hough_izgara.csv, hough_parametreleri.json, tespit_sonuclari.csv,
  outputs/figures/tespit/<görüntü>.png, outputs/figures/tespit_metrikleri.png

Çalıştırma:  python src/hucre_tespit.py
Uçtan uca sistem hucreleri_bul() ve eslestir() fonksiyonlarını buradan kullanır.
"""
import itertools
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Rectangle
from scipy.spatial import cKDTree

import ortak as o

OLCEK = 0.5  # Hough yarım çözünürlükte çalışır (4 kat az piksel); sonuçlar geri ölçeklenir
AYAR_GORUNTULERI = ["BEE_HOPE GIMONDE 2016_03_23 BL1_G FILE0634.JPG", "DSC_0818.JPG"]  # iki farklı kaynak
IZGARA = {
    "clahe": [2.0, 4.0],            # CLAHE kırpma sınırı
    "bulaniklik": [3, 5, 9],        # Gauss çekirdek boyu (küçük görüntüde)
    "canny": [40, 80, 120],         # param1: Canny üst eşiği
    "esik": [8, 12, 16, 20, 25, 30],  # param2: merkez oylama eşiği (küçük -> çok çember)
    "min_mesafe": [0.6, 0.75, 0.9],   # iki merkez arası en az mesafe (hücre aralığı cinsinden)
}
KOMSU_SECENEK = [False, True]
SUREC = 8
# Durum renkleri: doğru / yanlış / kaçırılan
TP_RENK, FP_RENK, FN_RENK = "#0ca30c", "#d03b3b", "#fab219"


# ----------------------------------------------------------------- tespit
def on_isle(bgr, clahe, bulaniklik):
    """Küçült -> gri ton -> CLAHE (yerel kontrastı artır) -> Gauss bulanıklığı (gürültüyü azalt)."""
    kucuk = cv2.resize(bgr, None, fx=OLCEK, fy=OLCEK, interpolation=cv2.INTER_AREA)
    gri = cv2.cvtColor(kucuk, cv2.COLOR_BGR2GRAY)
    gri = cv2.createCLAHE(clipLimit=clahe, tileGridSize=(8, 8)).apply(gri)
    return cv2.GaussianBlur(gri, (bulaniklik, bulaniklik), 0)


def hough(gri, canny, esik, min_mesafe):
    """HoughCircles; çemberleri (x, y, r) tam çözünürlüğe geri ölçekleyip döndürür."""
    a = o.HUCRE_ARALIGI * OLCEK  # küçük görüntüde hücre aralığı (~33 px)
    c = cv2.HoughCircles(gri, cv2.HOUGH_GRADIENT, dp=1, minDist=min_mesafe * a,
                         param1=canny, param2=esik,
                         minRadius=round(0.33 * a), maxRadius=round(0.60 * a))
    return np.empty((0, 3)) if c is None else c[0].astype(float) / OLCEK


def komsu_filtresi(xyr, en_az=2):
    """Petekte her hücrenin ~1 hücre aralığı uzakta 6 komşusu vardır. Çevresinde en az
    'en_az' başka tespit bulunmayan (tek başına duran: tahta, arka plan) çemberleri atar."""
    if len(xyr) == 0:
        return xyr
    komsular = cKDTree(xyr[:, :2]).query_ball_point(xyr[:, :2], 1.3 * o.HUCRE_ARALIGI)
    return xyr[np.array([len(k) - 1 for k in komsular]) >= en_az]


def hucreleri_bul(bgr, p):
    """BGR görüntüde hücreleri bulur. p: parametre sözlüğü. (N, 3) dizi: x, y, r (tam çözünürlük)."""
    xyr = hough(on_isle(bgr, p["clahe"], p["bulaniklik"]), p["canny"], p["esik"], p["min_mesafe"])
    return komsu_filtresi(xyr) if p["komsu_filtresi"] else xyr


def parametreleri_yukle():
    """Ayarlanmış Hough parametrelerini okur (önce bu betik çalıştırılmış olmalı)."""
    return json.loads((o.METRIK_KLASOR / "hough_parametreleri.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------- değerlendirme
def eslestir(tespit_xy, gt_xy, gt_r):
    """Bire bir eşleştirme. Mesafesi ilgili etiketin yarıçapından küçük çiftler, en yakından
    başlayarak eşlenir. Dönüş: (tespit eşlendi mi, etiket eşlendi mi) boolean dizileri."""
    t_esli, g_esli = np.zeros(len(tespit_xy), bool), np.zeros(len(gt_xy), bool)
    if len(tespit_xy) == 0 or len(gt_xy) == 0:
        return t_esli, g_esli
    ciftler = cKDTree(tespit_xy).sparse_distance_matrix(cKDTree(gt_xy), gt_r.max(), output_type="ndarray")
    ciftler = ciftler[ciftler["v"] < gt_r[ciftler["j"]]]
    for i, j, _ in ciftler[np.argsort(ciftler["v"])]:
        if not t_esli[i] and not g_esli[j]:
            t_esli[i] = g_esli[j] = True
    return t_esli, g_esli


def prf(tp, fp, fn):
    """Precision, recall, F1."""
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def ayar_isi(is_):
    """Bir ayar görüntüsü + bir ön işleme ayarı için tüm Hough kombinasyonlarını dener."""
    yol, clahe, bulaniklik, gt_xy, gt_r = is_
    gri = on_isle(cv2.imread(str(yol)), clahe, bulaniklik)
    sonuc = []
    for canny, esik, mm in itertools.product(IZGARA["canny"], IZGARA["esik"], IZGARA["min_mesafe"]):
        xyr = hough(gri, canny, esik, mm)
        for kf in KOMSU_SECENEK:
            t = komsu_filtresi(xyr) if kf else xyr
            te, ge = eslestir(t[:, :2], gt_xy, gt_r)
            sonuc.append(dict(clahe=clahe, bulaniklik=bulaniklik, canny=canny, esik=esik, min_mesafe=mm,
                              komsu_filtresi=kf, tp=int(te.sum()), fp=int((~te).sum()), fn=int((~ge).sum())))
    return sonuc


def degerlendir_isi(is_):
    """Bir test görüntüsünde en iyi parametrelerle tespit yapar, ölçer ve çizer.
    Dönüş: (özet sözlüğü, sınıf başına etiket/bulunan sayıları sözlüğü)."""
    yol, p, gt_xy, gt_r, gt_sinif, kume = is_
    bgr = cv2.imread(str(yol))
    xyr = hucreleri_bul(bgr, p)
    te, ge = eslestir(xyr[:, :2], gt_xy, gt_r)
    # Gevşek ölçüt: eşik = gerçek hücre yarıçapı (hücre aralığının yarısı, ~33 px)
    te2, _ = eslestir(xyr[:, :2], gt_xy, np.full(len(gt_xy), o.HUCRE_ARALIGI / 2))
    tespit_ciz(bgr, xyr, te, gt_xy, ge, f"{yol.name}  ({kume})",
               o.SEKIL_KLASOR / "tespit" / f"{yol.stem}.png")
    tp, fp, fn = int(te.sum()), int((~te).sum()), int((~ge).sum())
    ozet = dict(goruntu=yol.name, kume=kume, etiket=len(gt_xy), tespit=len(xyr), tp=tp, fp=fp, fn=fn,
                tp_gevsek=int(te2.sum()))
    # Hangi tür hücreler bulunuyor / kaçırılıyor? (sınıf başına recall için)
    sinif = {"goruntu": yol.name, "kume": kume}
    for s in o.SINIFLAR:
        sinif[f"etiket_{s}"] = int((gt_sinif == s).sum())
        sinif[f"bulunan_{s}"] = int((ge & (gt_sinif == s)).sum())
    return ozet, sinif


# ------------------------------------------------------------------ çizim
def tespit_ciz(bgr, xyr, t_esli, gt_xy, g_esli, baslik, yol, yari=400):
    """Sol: tüm görüntü (TP/FP/FN noktaları). Sağ: ortadaki 800x800 bölge, çemberlerle."""
    img = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    H, W = img.shape[:2]
    cx, cy = np.median(gt_xy, axis=0).astype(int)
    x0, y0 = int(np.clip(cx - yari, 0, W - 2 * yari)), int(np.clip(cy - yari, 0, H - 2 * yari))
    x1, y1 = x0 + 2 * yari, y0 + 2 * yari

    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, (sol, sag) = plt.subplots(1, 2, figsize=(16, 6.5), facecolor="#fcfcfb",
                                   gridspec_kw={"width_ratios": [W / H, 1]})
    sol.imshow(cv2.resize(img, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), extent=(0, W, H, 0))
    sag.imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    sol.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="white", linewidth=1.5))

    gruplar = [  # (ad, merkezler, yarıçaplar, renk, işaret)
        ("Doğru tespit (TP)", xyr[t_esli, :2], xyr[t_esli, 2], TP_RENK, "o"),
        ("Yanlış tespit (FP)", xyr[~t_esli, :2], xyr[~t_esli, 2], FP_RENK, "X"),
        ("Kaçırılan hücre (FN)", gt_xy[~g_esli], None, FN_RENK, "s"),
    ]
    lejant = []
    for ad, xy, r, renk, isaret in gruplar:
        sol.scatter(xy[:, 0], xy[:, 1], s=4, marker=isaret, color=renk, linewidths=0)
        ic = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
        if r is not None:  # tespitler: bulunan çemberi çiz
            for (x, y), rr in zip(xy[ic], r[ic]):
                sag.add_patch(Circle((x, y), rr, fill=False, edgecolor=renk, linewidth=1.8))
        sag.scatter(xy[ic, 0], xy[ic, 1], s=40, marker=isaret, color=renk, edgecolors="white", linewidths=0.7)
        lejant.append(Line2D([], [], linestyle="none", marker=isaret, markersize=9, markerfacecolor=renk,
                             markeredgecolor="white", label=f"{ad}: {len(xy)}"))
    sag.set_xlim(x0, x1); sag.set_ylim(y1, y0)
    tp, fp, fn = t_esli.sum(), (~t_esli).sum(), (~g_esli).sum()
    p, r, f1 = prf(tp, fp, fn)
    sol.set_title(baslik, fontsize=11, loc="left")
    sag.set_title(f"Yakın plan  |  P={p:.3f}  R={r:.3f}  F1={f1:.3f}", fontsize=11, loc="left")
    for ax in (sol, sag):
        ax.tick_params(colors="#52514e", labelsize=8)
    fig.legend(handles=lejant, loc="lower center", ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))  # üstte başlık, altta lejant için yer bırak
    fig.savefig(yol, dpi=130)
    plt.close(fig)


def metrik_grafigi(sonuc, yol):
    """Görüntü başına precision / recall / F1 yatay çubuk grafiği."""
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    df = sonuc.copy()
    # Kısa ad: dosya adının son parçası; ayar görüntüleri işaretli, toplam satırları olduğu gibi
    df["ad"] = [g if k == "toplam" else f"{g.split()[-1]}{' (ayar)' if k == 'ayar' else ''}"
                for g, k in zip(df.goruntu, df.kume)]
    seriler = [("Precision", "precision", "#2a78d6"), ("Recall", "recall", "#eb6834"), ("F1", "f1", "#1baf7a")]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(df) + 1.4), facecolor="#fcfcfb")
    y = np.arange(len(df))
    h = 0.26
    for k, (ad, sutun, renk) in enumerate(seriler):
        ax.barh(y + (k - 1) * h, df[sutun], height=h - 0.03, color=renk, label=ad)
    for yy, f in zip(y, df.f1):
        ax.text(1.005, yy + h, f"F1 {f:.3f}", va="center", fontsize=8, color="#0b0b0b")
    ax.set_yticks(y, df.ad, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12); ax.set_xticks(np.linspace(0, 1, 6))
    ax.grid(axis="x", color="#e1e0d9", linewidth=0.8); ax.set_axisbelow(True)
    ax.set_facecolor("#fcfcfb")
    for kenar in ("top", "right"):
        ax.spines[kenar].set_visible(False)
    ax.tick_params(colors="#52514e", length=0)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=9)
    ax.set_title("Hough tespiti: görüntü başına precision / recall / F1", fontsize=12, loc="left", pad=28)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


# -------------------------------------------------------------------- ana
def ayarla(yollar, gt):
    """2 ayar görüntüsünde ızgara araması yapar; en iyi parametreleri kaydedip döndürür."""
    isler = [(yollar[ad], c, b, *gt[ad])
             for ad in AYAR_GORUNTULERI for c in IZGARA["clahe"] for b in IZGARA["bulaniklik"]]
    with ProcessPoolExecutor(SUREC) as havuz:
        izgara = pd.DataFrame([s for liste in havuz.map(ayar_isi, isler) for s in liste])
    anahtar = list(IZGARA) + ["komsu_filtresi"]
    ozet = izgara.groupby(anahtar, as_index=False)[["tp", "fp", "fn"]].sum()  # 2 görüntü toplamı
    ozet[["precision", "recall", "f1"]] = [prf(*r) for r in ozet[["tp", "fp", "fn"]].to_numpy()]
    ozet = ozet.sort_values("f1", ascending=False)
    ozet.to_csv(o.METRIK_KLASOR / "hough_izgara.csv", index=False)
    en_iyi = {k: (v.item() if hasattr(v, "item") else v) for k, v in ozet.iloc[0][anahtar].items()}
    en_iyi["bulaniklik"], en_iyi["canny"], en_iyi["esik"] = (int(en_iyi[k]) for k in ("bulaniklik", "canny", "esik"))
    en_iyi["komsu_filtresi"] = bool(en_iyi["komsu_filtresi"])
    (o.METRIK_KLASOR / "hough_parametreleri.json").write_text(json.dumps(en_iyi, indent=2), encoding="utf-8")
    print(f"Izgara: {len(ozet)} kombinasyon. En iyi 5 (2 ayar görüntüsünün toplamı):")
    print(ozet.head(5).round(3).to_string(index=False))
    print("Seçilen parametreler:", en_iyi)
    return en_iyi


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Hough hücre tespiti: ayar + değerlendirme")
    ap.add_argument("--ayari-atla", action="store_true",
                    help="ızgara aramasını atla, kayıtlı parametrelerle yalnızca değerlendir ve çiz")
    args = ap.parse_args()

    o.METRIK_KLASOR.mkdir(parents=True, exist_ok=True)
    (o.SEKIL_KLASOR / "tespit").mkdir(parents=True, exist_ok=True)
    yollar = {p.name: p for p in o.test_goruntuleri()}
    te = o.test_etiketleri()
    gt = {ad: (g[["x", "y"]].to_numpy(float), g.yaricap.to_numpy(float)) for ad, g in te.groupby("goruntu")}
    gt_sinif = {ad: g.sinif.to_numpy() for ad, g in te.groupby("goruntu")}

    # 1) Ayar: 2 görüntüde ızgara araması (ya da kayıtlı parametreler)
    en_iyi = parametreleri_yukle() if args.ayari_atla else ayarla(yollar, gt)

    # 2) Değerlendirme: 13 görüntünün hepsinde çalıştır; raporu 11 görüntüde ver
    isler = [(yollar[ad], en_iyi, *gt[ad], gt_sinif[ad], "ayar" if ad in AYAR_GORUNTULERI else "rapor")
             for ad in sorted(gt)]
    with ProcessPoolExecutor(SUREC) as havuz:
        ciktilar = list(havuz.map(degerlendir_isi, isler))
    sonuc = pd.DataFrame([c[0] for c in ciktilar])
    sonuc = sonuc.sort_values(["kume", "goruntu"], ascending=[False, True]).reset_index(drop=True)

    # Sınıf başına tespit recall'u (11 rapor görüntüsü): hangi hücre türü ne oranda bulunuyor
    sd = pd.DataFrame([c[1] for c in ciktilar])
    sd = sd[sd.kume == "rapor"]
    sinif_recall = pd.DataFrame({
        "etiket": [sd[f"etiket_{s}"].sum() for s in o.SINIFLAR],
        "bulunan": [sd[f"bulunan_{s}"].sum() for s in o.SINIFLAR]}, index=o.SINIFLAR)
    sinif_recall["recall"] = sinif_recall.bulunan / sinif_recall.etiket
    sinif_recall.round(4).to_csv(o.METRIK_KLASOR / "tespit_sinif_recall.csv", index_label="sinif")
    for ad, alt in [("TOPLAM (11 rapor)", sonuc[sonuc.kume == "rapor"]), ("TOPLAM (2 ayar)", sonuc[sonuc.kume == "ayar"])]:
        sonuc.loc[len(sonuc)] = [ad, "toplam", *alt[["etiket", "tespit", "tp", "fp", "fn", "tp_gevsek"]].sum()]
    sonuc[["precision", "recall", "f1"]] = [prf(*r) for r in sonuc[["tp", "fp", "fn"]].to_numpy()]
    # Gevşek ölçütle F1 (eşik ~33 px): konumlandırma hatasının etkisini görmek için
    sonuc["f1_gevsek"] = [prf(t, n - t, e - t)[2] for t, n, e in sonuc[["tp_gevsek", "tespit", "etiket"]].to_numpy()]
    sonuc.round(4).to_csv(o.METRIK_KLASOR / "tespit_sonuclari.csv", index=False)
    print()
    print(sonuc.drop(columns=["tp_gevsek"]).round(3).to_string(index=False))
    print("\nSınıf başına tespit recall'u (11 rapor görüntüsü):")
    print(sinif_recall.round(3).to_string())
    metrik_grafigi(sonuc, o.SEKIL_KLASOR / "tespit_metrikleri.png")
    print("Kaydedildi: outputs/metrics/(hough_izgara.csv, hough_parametreleri.json, tespit_sonuclari.csv, "
          "tespit_sinif_recall.csv), outputs/figures/tespit/, outputs/figures/tespit_metrikleri.png")


if __name__ == "__main__":
    main()
