"""Veri setini inceler: görüntü sayıları, sınıf dağılımı, görüntü boyutları.

Çalıştırma:  python src/veri_incele.py
Çıktı:       konsola özet + outputs/figures/sinif_dagilimi.png
"""
from collections import Counter

import matplotlib

matplotlib.use("Agg")  # pencere açmadan doğrudan dosyaya çiz
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

import ortak as o


def baslik(metin):
    print(f"\n=== {metin} ===")


def boyut_ve_yon(yol):
    """Görüntüyü çözmeden (yalnızca dosya başlığından) genişlik, yükseklik, EXIF yönü okur."""
    with Image.open(yol) as im:
        return im.width, im.height, im.getexif().get(274, 1)  # 274 = Orientation etiketi


def boyut_tablosu(yollar):
    """Verilen görüntülerin boyutlarını tablo olarak döndürür."""
    satirlar = [(p.name, *boyut_ve_yon(p)) for p in yollar]
    return pd.DataFrame(satirlar, columns=["goruntu", "genislik", "yukseklik", "exif_yon"])


def boyut_ozeti(ad, boyutlar, etiketler):
    """Boyut dağılımını yazar ve etiket koordinatlarının görüntü içinde kaldığını denetler."""
    print(f"{ad}: {len(boyutlar)} görüntü")
    for (g, y), n in Counter(zip(boyutlar.genislik, boyutlar.yukseklik)).most_common():
        print(f"  {g} x {y} piksel ({g * y / 1e6:.1f} MP): {n} görüntü")
    print(f"  EXIF yön değerleri: {dict(Counter(boyutlar.exif_yon))}  (1 = döndürme yok)")
    b = etiketler.merge(boyutlar, on="goruntu")
    disarida = ((b.x >= b.genislik) | (b.y >= b.yukseklik) | (b.x < 0) | (b.y < 0)).sum()
    print(f"  Görüntü sınırı dışında kalan etiket: {disarida} / {len(b)}")


def dagilim_ciz(dagilimlar, yol):
    """Sınıf dağılımlarını yan yana yatay çubuk grafik olarak kaydeder."""
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, eksenler = plt.subplots(1, len(dagilimlar), figsize=(11, 4.2), facecolor="#fcfcfb")
    for ax, (ad, sayilar) in zip(eksenler, dagilimlar.items()):
        toplam = sayilar.sum()
        ax.barh(o.SINIFLAR, sayilar.values, height=0.6,
                color=[o.RENKLER[s] for s in o.SINIFLAR])
        # Her çubuğun ucuna sayı ve yüzde yaz
        for i, n in enumerate(sayilar.values):
            sayi = f"{n:,}".replace(",", ".")  # binlik ayırıcı nokta
            yuzde = f"{100 * n / toplam:.1f}".replace(".", ",")  # ondalık ayırıcı virgül
            ax.text(n, i, f"  {sayi} (%{yuzde})", va="center", fontsize=9, color="#0b0b0b")
        ax.set_title(ad, fontsize=11, color="#0b0b0b", loc="left")
        ax.set_xlabel("Hücre sayısı", fontsize=9, color="#52514e")
        ax.set_xlim(0, sayilar.max() * 1.35)  # yazılar için sağda boşluk
        ax.invert_yaxis()  # ilk sınıf en üstte
        ax.set_facecolor("#fcfcfb")
        ax.grid(axis="x", color="#e1e0d9", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors="#52514e", labelsize=9, length=0)
        for kenar in ("top", "right", "bottom"):
            ax.spines[kenar].set_visible(False)
        ax.spines["left"].set_color("#c3c2b7")
    fig.suptitle("Sınıf dağılımı (etiketli hücre sayısı)", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main():
    # --- 1) Görüntü sayıları ---
    baslik("Görüntü sayıları")
    secili = set(o.egitim_listesi())
    diskte = {p.name: p for p in o.EGITIM_KLASOR.iterdir() if p.is_file()}
    test_yollar = o.test_goruntuleri()
    print(f"labeled_urls.csv'deki eğitim görüntüsü : {len(secili)}")
    print(f"train_images klasöründeki dosya        : {len(diskte)}")
    print(f"  listede olup diskte olan             : {len(secili & diskte.keys())}")
    print(f"  listede olup diskte OLMAYAN          : {len(secili - diskte.keys())}")
    print(f"  diskte olup listede olmayan (fazla)  : {len(diskte.keys() - secili)}")
    print(f"test_images altındaki görüntü          : {len(test_yollar)}")

    # --- 2) Etiketler ---
    baslik("Etiketler")
    tum = o.egitim_etiketleri(sadece_secili=False)
    egitim = tum[tum.goruntu.isin(secili)]
    test = o.test_etiketleri()
    for ad, df in [("Eğitim (csv'nin tamamı)", tum), ("Eğitim (seçili 600)", egitim), ("Test", test)]:
        h = df.groupby("goruntu").size()  # görüntü başına hücre sayısı
        print(f"{ad}: {len(df)} hücre, {len(h)} görüntü | görüntü başına hücre: "
              f"en az {h.min()}, ortanca {h.median():.0f}, ortalama {h.mean():.0f}, en çok {h.max()}")
    print(f"Etiketi olup diskte bulunmayan test görüntüsü: "
          f"{sorted(set(test.goruntu) - {p.name for p in test_yollar}) or 'yok'}")
    print(f"Test hücre yarıçapı: en az {test.yaricap.min()}, ortanca {test.yaricap.median():.0f}, "
          f"ortalama {test.yaricap.mean():.1f}, en çok {test.yaricap.max()}")
    bilinmeyen = (set(egitim.sinif) | set(test.sinif)) - set(o.SINIFLAR)
    print(f"Beklenmeyen sınıf adı: {bilinmeyen or 'yok'}")

    # --- 3) Sınıf dağılımı ---
    baslik("Sınıf dağılımı")
    dagilimlar = {
        f"Eğitim ({egitim.goruntu.nunique()} görüntü)":
            egitim.sinif.value_counts().reindex(o.SINIFLAR, fill_value=0),
        f"Test ({test.goruntu.nunique()} görüntü)":
            test.sinif.value_counts().reindex(o.SINIFLAR, fill_value=0),
    }
    tablo = pd.DataFrame(dagilimlar)
    tablo.loc["TOPLAM"] = tablo.sum()
    for sutun in list(tablo.columns):  # her sayı sütununun yanına yüzdesini ekle
        tablo[sutun + " %"] = (100 * tablo[sutun] / tablo[sutun].iloc[:-1].sum()).round(1)
    print(tablo.to_string())

    # --- 4) Görüntü boyutları ---
    baslik("Görüntü boyutları")
    egitim_boyut = boyut_tablosu([diskte[a] for a in sorted(secili & diskte.keys())])
    test_boyut = boyut_tablosu(test_yollar)
    boyut_ozeti("Eğitim", egitim_boyut, egitim)
    boyut_ozeti("Test", test_boyut, test)

    # --- 5) Grafik ---
    o.SEKIL_KLASOR.mkdir(parents=True, exist_ok=True)
    yol = o.SEKIL_KLASOR / "sinif_dagilimi.png"
    dagilim_ciz(dagilimlar, yol)
    baslik("Grafik")
    print(f"Kaydedildi: {yol}")


if __name__ == "__main__":
    main()
