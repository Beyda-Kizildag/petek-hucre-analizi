"""Aşama 6 (devam): 13 test görüntüsünde sayım hatası (MAE) ve test setinde sınıflandırma.

İki senaryo:
  A) Uçtan uca: Hough tespiti + en iyi model -> sistemin gerçek sayım hatası.
  B) Etiket konumlarıyla: hücre merkezleri labels_test.csv'den alınır, yalnızca sınıflandırılır
     -> tespit hatası olmadan sınıflandırıcının payı. B'de SVM ve CNN'in ikisi de ölçülür;
     bu, iki yöntemin eğitimde hiç kullanılmamış 13 görüntüdeki karşılaştırmasıdır.
MAE (sınıf başına): 13 görüntüde |tahmin edilen sayı - gerçek sayı| ortalaması.
Oran hatası: yavru / bal / polen yüzdelerindeki mutlak farkın ortalaması (yüzde puanı).

Çıktılar: outputs/metrics/sayim_goruntu.csv, sayim_mae.csv, oran_hatasi.csv, test_siniflandirma.json,
          outputs/figures/sayim_mae.png, oranlar.png, karisiklik_test_svm.png, karisiklik_test_cnn.png,
          outputs/figures/analiz/<görüntü>.png (uçtan uca işaretli görseller)
Çalıştırma:  python src/sayim_degerlendir.py
"""
import json
import time

import cv2
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import hucre_tespit as ht
import klasik_siniflandirici as ks
import ortak as o
import petek_analiz as pa

ORAN_GRUPLARI = ["Yavru", "Bal", "Polen"]


def stil(ax):
    """Grafiklerde ortak sade eksen görünümü."""
    ax.set_facecolor("#fcfcfb")
    ax.grid(color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e", length=0)
    for kenar in ("top", "right"):
        ax.spines[kenar].set_visible(False)


def mae_grafigi(mae, senaryolar, yol):
    """Sınıf başına sayım MAE'si: iki senaryo yan yana (koyu = uçtan uca, açık = etiket konumlu)."""
    renkler = ["#1c5cab", "#86b6ef"]
    x, w = np.arange(len(o.SINIFLAR)), 0.38
    fig, ax = plt.subplots(figsize=(10, 4.6), facecolor="#fcfcfb")
    for k, (ad, renk) in enumerate(zip(senaryolar.values(), renkler)):
        degerler = mae.loc[o.SINIFLAR, ad].to_numpy()
        ax.bar(x + (k - 0.5) * w, degerler, width=w - 0.04, color=renk, label=ad)
        for xx, d in zip(x, degerler):
            ax.text(xx + (k - 0.5) * w, d, f"{d:.0f}", ha="center", va="bottom", fontsize=8, color="#0b0b0b")
    ax.set_xticks(x, o.SINIFLAR)
    ax.set_ylabel("Görüntü başına ortalama mutlak hata (hücre)", color="#52514e")
    stil(ax)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=10)
    ax.set_title("Sınıf başına sayım hatası (MAE), 13 test görüntüsü", fontsize=12, loc="left", pad=26)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def oran_grafigi(df, senaryolar, yol):
    """Yavru / bal / polen yüzdeleri: gerçek (x) ve tahmin (y); köşegen = hatasız tahmin."""
    fig, eksenler = plt.subplots(1, 3, figsize=(13, 4.6), facecolor="#fcfcfb")
    stiller = [dict(color="#1c5cab", s=40), dict(facecolors="none", edgecolors="#3987e5", s=40, linewidths=1.5)]
    for ax, g in zip(eksenler, ORAN_GRUPLARI):
        gercek = df[f"gercek_%{g}"]
        ust = max(gercek.max(), *(df[f"{k}_%{g}"].max() for k in senaryolar)) * 1.1 + 1
        ax.plot([0, ust], [0, ust], color="#c3c2b7", linewidth=1)
        for (k, ad), st in zip(senaryolar.items(), stiller):
            hata = np.abs(df[f"{k}_%{g}"] - gercek).mean()
            ax.scatter(gercek, df[f"{k}_%{g}"], label=f"{ad} (ort. hata {hata:.1f} puan)", **st)
        ax.set_xlim(0, ust)
        ax.set_ylim(0, ust)
        ax.set_aspect("equal")
        ax.set_title(f"{g} %", fontsize=11, loc="left")
        ax.set_xlabel("Gerçek (etiketlerden)", color="#52514e")
        ax.set_ylabel("Tahmin", color="#52514e")
        stil(ax)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Petek oranları: 13 test görüntüsünde gerçek ve tahmin", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(yol, dpi=150, bbox_inches="tight")  # eşit eksenlerde etiket kırpılmasın
    plt.close(fig)


def grafikleri_yeniden_ciz():
    """Kayıtlı CSV'lerden yalnızca grafikleri yeniden üretir (değerlendirmeyi tekrarlamadan)."""
    en_iyi = pa.en_iyi_model_adi()
    senaryolar = {"uctan_uca": f"Uçtan uca (Hough + {en_iyi.upper()})",
                  f"konum_{en_iyi}": f"Etiket konumlarıyla (yalnız {en_iyi.upper()})"}
    df = pd.read_csv(o.METRIK_KLASOR / "sayim_goruntu.csv")
    mae = pd.read_csv(o.METRIK_KLASOR / "sayim_mae.csv", index_col="sinif")
    mae_grafigi(mae, senaryolar, o.SEKIL_KLASOR / "sayim_mae.png")
    oran_grafigi(df, senaryolar, o.SEKIL_KLASOR / "oranlar.png")
    print("Grafikler yeniden çizildi: outputs/figures/sayim_mae.png, oranlar.png")


def sayilari_ekle(kayit, ad, dizi):
    """Bir senaryonun sınıf sayılarını ve grup yüzdelerini kayda ekler."""
    sayi, yuzde = pa.ozetle(dizi)
    kayit[f"{ad}_toplam"] = len(dizi)
    kayit.update({f"{ad}_{s}": int(sayi[s]) for s in o.SINIFLAR})
    kayit.update({f"{ad}_%{gr}": yuzde[gr] for gr in pa.GRUPLAR})


def main():
    import argparse
    ap = argparse.ArgumentParser(description="13 test görüntüsünde sayım hatası ve test sınıflandırması")
    ap.add_argument("--sadece-grafik", action="store_true", help="kayıtlı CSV'lerden yalnızca grafikleri çiz")
    t0 = time.time()
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    if ap.parse_args().sadece_grafik:
        return grafikleri_yeniden_ciz()
    en_iyi = pa.en_iyi_model_adi()
    secili = pa.Siniflandirici(en_iyi)  # uçtan uca senaryoda kullanılan model
    parametre = ht.parametreleri_yukle()
    te = o.test_etiketleri()
    sinif_no = {s: i for i, s in enumerate(o.SINIFLAR)}
    (o.SEKIL_KLASOR / "analiz").mkdir(parents=True, exist_ok=True)
    print(f"Uçtan uca model: {en_iyi.upper()} (doğrulama makro F1'ine göre)", flush=True)

    # A) Uçtan uca: her görüntüde tespit + sınıflandırma; B için etiket konumlarındaki kesitler toplanır
    satirlar, gercek_tum, kesit_tum = [], [], []
    for yol in o.test_goruntuleri():
        t = time.time()
        bgr = cv2.imread(str(yol))
        g = te[te.goruntu == yol.name]
        gercek = g.sinif.map(sinif_no).to_numpy()
        xyr, uc = pa.analiz_et(bgr, secili, parametre)
        kesit_tum.append(pa.kesitleri_al(bgr, g[["x", "y"]].to_numpy()))
        gercek_tum.append(gercek)

        kayit = {"goruntu": yol.name, "kume": "ayar" if yol.name in ht.AYAR_GORUNTULERI else "rapor"}
        sayilari_ekle(kayit, "gercek", gercek)
        sayilari_ekle(kayit, "uctan_uca", uc)
        satirlar.append(kayit)
        baslik = f"{yol.name}  |  Hough + {en_iyi.upper()}  |  " + "  ".join(
            f"{gr} %{kayit[f'uctan_uca_%{gr}']:.1f} (gerçek %{kayit[f'gercek_%{gr}']:.1f})" for gr in ORAN_GRUPLARI)
        pa.analiz_ciz(bgr, xyr, uc, baslik, o.SEKIL_KLASOR / "analiz" / f"{yol.stem}.png")
        print(f"{yol.name}: {len(xyr)} tespit / {len(g)} etiket | {time.time() - t:.0f} sn", flush=True)

    # B) Etiket konumlarında yalnız sınıflandırma: 13 görüntünün kesitleri birlikte, iki model
    t = time.time()
    K, y = np.concatenate(kesit_tum), np.concatenate(gercek_tum)
    sinir = np.cumsum([0] + [len(g) for g in gercek_tum])
    cnn = secili if en_iyi == "cnn" else pa.Siniflandirici("cnn")
    svm = joblib.load(o.MODEL_KLASOR / "svm.joblib")
    konum = {"cnn": cnn(K), "svm": ks.paralel_tahmin(svm, ks.paralel_oznitelik(K))}
    for i, kayit in enumerate(satirlar):
        sayilari_ekle(kayit, f"konum_{en_iyi}", konum[en_iyi][sinir[i]:sinir[i + 1]])
    print(f"Etiket konumlarında sınıflandırma ({len(K)} kesit, iki model): {time.time() - t:.0f} sn", flush=True)

    # Görüntü bazında sayılar
    df = pd.DataFrame(satirlar)
    df.round(2).to_csv(o.METRIK_KLASOR / "sayim_goruntu.csv", index=False)

    # Sınıf başına sayım MAE'si
    senaryolar = {"uctan_uca": f"Uçtan uca (Hough + {en_iyi.upper()})",
                  f"konum_{en_iyi}": f"Etiket konumlarıyla (yalnız {en_iyi.upper()})"}
    rapor = df.kume == "rapor"
    satir_adlari = o.SINIFLAR + ["toplam"]
    mae = pd.DataFrame(index=satir_adlari)
    for k, ad in senaryolar.items():
        mae[ad] = [np.abs(df[f"{k}_{s}"] - df[f"gercek_{s}"]).mean() for s in satir_adlari]
    mae[f"Uçtan uca, yalnız 11 rapor görüntüsü"] = [
        np.abs(df.loc[rapor, f"uctan_uca_{s}"] - df.loc[rapor, f"gercek_{s}"]).mean() for s in satir_adlari]
    mae["Ortalama gerçek sayı"] = [df[f"gercek_{s}"].mean() for s in satir_adlari]
    # utf-8-sig: Türkçe başlıklar Excel'de doğru görünsün
    mae.round(1).to_csv(o.METRIK_KLASOR / "sayim_mae.csv", index_label="sinif", encoding="utf-8-sig")

    # Yavru / bal / polen oran hatası (yüzde puanı)
    oran = pd.DataFrame({ad: [np.abs(df[f"{k}_%{g}"] - df[f"gercek_%{g}"]).mean() for g in ORAN_GRUPLARI]
                         for k, ad in senaryolar.items()}, index=ORAN_GRUPLARI)
    oran.round(2).to_csv(o.METRIK_KLASOR / "oran_hatasi.csv", index_label="grup", encoding="utf-8-sig")

    # Test setinde sınıflandırma (etiket konumlarında), iki model
    test = {}
    for ad in ("svm", "cnn"):
        test[ad] = o.siniflandirma_metrikleri(y, konum[ad])
        o.karisiklik_ciz(test[ad]["karisiklik"], f"{ad.upper()}: test seti (13 görüntü, etiket konumları)  |  "
                         f"accuracy {test[ad]['accuracy']:.3f}, makro F1 {test[ad]['macro_f1']:.3f}",
                         o.SEKIL_KLASOR / f"karisiklik_test_{ad}.png")
    (o.METRIK_KLASOR / "test_siniflandirma.json").write_text(json.dumps(test, indent=2, ensure_ascii=False),
                                                             encoding="utf-8")
    mae_grafigi(mae, senaryolar, o.SEKIL_KLASOR / "sayim_mae.png")
    oran_grafigi(df, senaryolar, o.SEKIL_KLASOR / "oranlar.png")

    print("\nSayım MAE (hücre / görüntü):")
    print(mae.round(1).to_string())
    print("\nOran hatası (yüzde puanı):")
    print(oran.round(2).to_string())
    print("\nTest seti sınıflandırma (etiket konumları):")
    for ad, m in test.items():
        print(f"  {ad.upper()}: accuracy {m['accuracy']:.4f}, makro F1 {m['macro_f1']:.4f} | F1: " +
              ", ".join(f"{s} {m['sinif'][s]['f1']:.2f}" for s in o.SINIFLAR))
    print(f"\nToplam süre: {time.time() - t0:.0f} sn")


if __name__ == "__main__":
    main()
