"""Aşama 2: Hücre kesitlerini çıkarır.

- Seçili 600 eğitim görüntüsündeki her etiketli hücreden 64x64 kesit alır ve
  outputs/patches/<sınıf>/<id>.png olarak kaydeder (dontcare -> other).
- Görüntü bazında %80 eğitim / %20 doğrulama ayrımı yapar -> outputs/ayrim.csv
- Kesitlerin hepsini tek dizide de saklar (outputs/patches/kesitler_64.npy, RGB);
  sırası outputs/patches/kesitler.csv'dedir. SVM ve CNN aynı kesitleri buradan okur.
- Her sınıftan örnek kesit ızgarası: outputs/figures/kesit_ornekleri.png

Çalıştırma:  python src/kesit_cikar.py
"""
from concurrent.futures import ProcessPoolExecutor

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from scipy.spatial import cKDTree

import ortak as o

TOHUM = 42
DOGRULAMA_ORANI = 0.20
YAKIN_ESIK = 10  # px: aynı hücreye iki kez konmuş etiketleri yakalamak için
SUREC = 8        # paralel süreç sayısı (CLAUDE.md: en fazla 8)


def tekrarlari_temizle(df):
    """Aynı görüntüde birbirine 10 pikselden yakın etiket çiftlerini temizler.
    Sınıfları aynıysa birini tutar; farklıysa etiket çelişkili olduğu için ikisini de atar."""
    atilacak, celiskili = set(), 0
    for _, g in df.groupby("goruntu"):
        xy, idx, sinif = g[["x", "y"]].to_numpy(float), g.index.to_numpy(), g.sinif.to_numpy()
        for i, j in cKDTree(xy).query_pairs(YAKIN_ESIK):
            if sinif[i] == sinif[j]:
                atilacak.add(idx[j])
            else:
                atilacak.update((idx[i], idx[j]))
                celiskili += 1
    print(f"Yakın/tekrarlı etiket: {len(atilacak)} satır atıldı ({celiskili} çelişkili çift)")
    return df.drop(index=list(atilacak))


def ayrim_yap(adlar):
    """Görüntü adlarını karıştırıp %20'sini doğrulamaya ayırır (aynı görüntü iki tarafa düşmez)."""
    adlar = np.array(sorted(adlar))
    np.random.default_rng(TOHUM).shuffle(adlar)
    n_dog = round(len(adlar) * DOGRULAMA_ORANI)
    return pd.DataFrame({"goruntu": adlar,
                         "ayrim": ["dogrulama"] * n_dog + ["egitim"] * (len(adlar) - n_dog)})


def goruntu_isle(is_):
    """Bir görüntüyü okur, etiketli hücrelerin kesitlerini PNG olarak yazar ve RGB dizi döndürür.
    (Ayrı süreçte çalışır; büyük görüntü bir kez okunur.)"""
    ad, satirlar = is_
    bgr = cv2.imread(str(o.EGITIM_KLASOR / ad))
    kesitler = np.empty((len(satirlar), o.KESIT, o.KESIT, 3), np.uint8)
    for k, (id_, x, y, sinif) in enumerate(satirlar):
        kesit = o.kesit_al(bgr, x, y)
        cv2.imwrite(str(o.KESIT_KLASOR / sinif / f"{id_}.png"), kesit)  # imwrite BGR bekler
        kesitler[k] = kesit[:, :, ::-1]  # diziye RGB olarak koy
    return kesitler


def izgara_ciz(df, kesitler, yol, adet=10):
    """Her sınıftan rastgele 'adet' kesiti bir satırda gösteren ızgara görseli."""
    rng = np.random.default_rng(TOHUM)
    fig, eksenler = plt.subplots(len(o.SINIFLAR), adet, figsize=(adet * 1.15 + 1.6, len(o.SINIFLAR) * 1.25),
                                 facecolor="#fcfcfb")
    for r, sinif in enumerate(o.SINIFLAR):
        idx = np.flatnonzero(df.sinif.to_numpy() == sinif)
        for c, i in enumerate(rng.choice(idx, adet, replace=False)):
            ax = eksenler[r, c]
            ax.imshow(kesitler[i])
            ax.set_xticks([]); ax.set_yticks([])
            for kenar in ax.spines.values():
                kenar.set_visible(False)
        # Satır başlığı: sınıf adı + kesit sayısı; soldaki renkli şerit sınıf rengidir
        ax0 = eksenler[r, 0]
        ax0.text(-0.12, 0.5, f"{sinif}\n{len(idx):,}".replace(",", "."), transform=ax0.transAxes,
                 ha="right", va="center", fontsize=10, color="#0b0b0b")
        ax0.add_patch(Rectangle((-0.07, 0.1), 0.035, 0.8, transform=ax0.transAxes,
                                color=o.RENKLER[sinif], clip_on=False))
    fig.suptitle("Sınıf başına örnek 64x64 kesitler (satırdaki sayı: toplam kesit)",
                 fontsize=12, x=0.01, ha="left")
    fig.subplots_adjust(left=0.13, right=0.99, top=0.93, bottom=0.01, wspace=0.06, hspace=0.08)
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main():
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    # 1) Etiketler: yalnızca seçili 600 görüntü, tekrarlar temizlenmiş
    df = tekrarlari_temizle(o.egitim_etiketleri())

    # 2) Görüntü bazında ayrım
    ayrim = ayrim_yap(o.egitim_listesi())
    ayrim["hucre_sayisi"] = ayrim.goruntu.map(df.goruntu.value_counts()).fillna(0).astype(int)
    o.CIKTI.mkdir(exist_ok=True)
    ayrim.sort_values(["ayrim", "goruntu"]).to_csv(o.CIKTI / "ayrim.csv", index=False)
    df = df.merge(ayrim[["goruntu", "ayrim"]], on="goruntu")
    df = df.sort_values(["goruntu", "id"]).reset_index(drop=True)  # görüntü sırasına diz
    df["dosya"] = "patches/" + df.sinif + "/" + df.id.astype(str) + ".png"

    # 3) Kesitleri paralel çıkar (her süreç bir görüntüyü işler)
    for sinif in o.SINIFLAR:
        (o.KESIT_KLASOR / sinif).mkdir(parents=True, exist_ok=True)
    isler = [(ad, list(g[["id", "x", "y", "sinif"]].itertuples(index=False, name=None)))
             for ad, g in df.groupby("goruntu", sort=True)]
    with ProcessPoolExecutor(SUREC) as havuz:
        parcalar = list(havuz.map(goruntu_isle, isler))  # map sırayı korur
    kesitler = np.concatenate(parcalar)
    assert len(kesitler) == len(df)

    np.save(o.KESIT_KLASOR / "kesitler_64.npy", kesitler)
    df[["id", "goruntu", "x", "y", "sinif", "ayrim", "dosya"]].to_csv(
        o.KESIT_KLASOR / "kesitler.csv", index=False)

    # 4) Özet
    print(f"Toplam kesit: {len(df)}  |  dizi boyutu: {kesitler.shape}")
    print(f"Görüntü: eğitim {(ayrim.ayrim == 'egitim').sum()}, doğrulama {(ayrim.ayrim == 'dogrulama').sum()}")
    tablo = pd.crosstab(df.sinif, df.ayrim).reindex(o.SINIFLAR)[["egitim", "dogrulama"]]
    tablo["dogrulama %"] = (100 * tablo.dogrulama / tablo.sum(axis=1)).round(1)
    tablo.loc["TOPLAM"] = [tablo.egitim.sum(), tablo.dogrulama.sum(),
                           round(100 * tablo.dogrulama.sum() / len(df), 1)]
    print(tablo.to_string())

    # 5) Örnek ızgara
    izgara_ciz(df, kesitler, o.SEKIL_KLASOR / "kesit_ornekleri.png")
    print("Kaydedildi: outputs/ayrim.csv, outputs/patches/, outputs/figures/kesit_ornekleri.png")


if __name__ == "__main__":
    main()
