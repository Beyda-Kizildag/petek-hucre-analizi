"""Aşama 5 (devam): Klasik (SVM) ve CNN sınıflandırıcılarını yan yana karşılaştırır.

İki model de aynı doğrulama kesitleriyle ölçüldü (aynı görüntü bazlı ayrım).
Girdi:  outputs/metrics/svm_dogrulama.json, cnn_dogrulama.json
Çıktı:  outputs/metrics/karsilastirma.csv, outputs/figures/karsilastirma_f1.png
Çalıştırma:  python src/karsilastir.py
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import ortak as o

# (ad, metrik dosyası, çubuk rengi): klasik yöntem gri (temel), CNN mavi
MODELLER = [("SVM", "svm_dogrulama.json", "#898781"), ("CNN", "cnn_dogrulama.json", "#2a78d6")]


def tablo_olustur(sonuc):
    """Accuracy, makro F1 ve sınıf bazında F1'i tek tabloda toplar."""
    satirlar = {"Accuracy": {ad: m["accuracy"] for ad, m in sonuc.items()},
                "Makro F1": {ad: m["macro_f1"] for ad, m in sonuc.items()}}
    for s in o.SINIFLAR:
        satirlar[f"F1 {s}"] = {ad: m["sinif"][s]["f1"] for ad, m in sonuc.items()}
    tablo = pd.DataFrame(satirlar).T
    tablo["Fark (CNN - SVM)"] = tablo.CNN - tablo.SVM
    return tablo


def grafik_ciz(tablo, yol):
    """Sınıf bazında F1 ile makro F1 ve accuracy'yi iki model için gruplu çubuklarla çizer."""
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    gruplar = o.SINIFLAR + ["Makro F1", "Accuracy"]
    satir = [f"F1 {s}" for s in o.SINIFLAR] + ["Makro F1", "Accuracy"]
    x = np.arange(len(gruplar)) + np.array([0] * len(o.SINIFLAR) + [0.6, 0.6])  # özetleri biraz ayır
    w = 0.38
    fig, ax = plt.subplots(figsize=(11, 4.8), facecolor="#fcfcfb")
    for k, (ad, _, renk) in enumerate(MODELLER):
        degerler = tablo.loc[satir, ad].to_numpy()
        ax.bar(x + (k - 0.5) * w, degerler, width=w - 0.04, color=renk, label=ad)
        for xx, d in zip(x[-2:], degerler[-2:]):  # yalnızca özet çubuklarına değer yaz
            ax.text(xx + (k - 0.5) * w, d + 0.01, f"{d:.3f}", ha="center", va="bottom", fontsize=8.5,
                    color="#0b0b0b")
    ax.set_xticks(x, gruplar)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1 / accuracy", color="#52514e")
    ax.set_facecolor("#fcfcfb")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors="#52514e", length=0)
    for kenar in ("top", "right"):
        ax.spines[kenar].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=10)
    ax.set_title("Doğrulama seti: SVM (renk + doku) ve MobileNetV2 karşılaştırması", fontsize=12,
                 loc="left", pad=26)
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main():
    sonuc = {ad: json.loads((o.METRIK_KLASOR / dosya).read_text(encoding="utf-8"))
             for ad, dosya, _ in MODELLER}
    tablo = tablo_olustur(sonuc)
    tablo.round(4).to_csv(o.METRIK_KLASOR / "karsilastirma.csv", index_label="metrik")
    grafik_ciz(tablo, o.SEKIL_KLASOR / "karsilastirma_f1.png")
    print(tablo.round(3).to_string())
    print(f"\nEğitim süresi: SVM {sonuc['SVM']['egitim_suresi_sn']:.0f} sn (CPU), "
          f"CNN {sonuc['CNN']['egitim_suresi_sn']:.0f} sn (GPU, {sonuc['CNN']['epok']} epok)")
    print("Kaydedildi: outputs/metrics/karsilastirma.csv, outputs/figures/karsilastirma_f1.png")


if __name__ == "__main__":
    main()
