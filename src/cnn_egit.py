"""Aşama 5: CNN sınıflandırıcı — MobileNetV2 ile transfer öğrenme (RTX 4060).

- SVM ile AYNI kesitler (outputs/patches/kesitler_64.npy) ve AYNI görüntü bazlı ayrım kullanılır.
- ImageNet'te önceden eğitilmiş MobileNetV2'nin son katmanı 7 sınıfa göre değiştirilir,
  ardından ağın tamamı ince ayarlanır.
- Kesitler 64x64 -> 128x128 büyütülür; batch 64; karışık hassasiyet (torch.autocast, float16).
- Bütün kesitler uint8 olarak GPU belleğinde tutulur (~600 MB). Böylece DataLoader/num_workers
  gerekmez (Windows'taki çoklu süreç sorunları da olmaz); veri çoğaltma da GPU'da yapılır.
- En iyi epok doğrulama accuracy'sine göre seçilip kaydedilir.
- Not: channels_last bellek düzeni ve cudnn.benchmark denendi; bu sürücü/cuDNN sürümünde
  MobileNetV2'nin depthwise katmanlarını yavaşlattığı için (adım 2 kat, ilk adım ~2 dk) kapalı.

Çıktılar: outputs/models/mobilenetv2_en_iyi.pt, outputs/metrics/cnn_gecmis.csv, cnn_dogrulama.json,
          outputs/figures/cnn_egitim_egrileri.png, outputs/figures/karisiklik_cnn.png
Çalıştırma:  python src/cnn_egit.py
"""
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

import ortak as o

TOHUM = 42
GIRIS = 128   # ağa giren görüntü boyu
BATCH = 64
EPOK = 15
LR = 1e-3     # en yüksek öğrenme oranı (OneCycle: önce ısınma, sonra kosinüsle azalma)
MODEL_YOLU = o.MODEL_KLASOR / "mobilenetv2_en_iyi.pt"
ORT = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)  # ImageNet normalizasyonu
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def model_olustur(onegitimli=True):
    """MobileNetV2 (isteğe bağlı ImageNet ağırlıklı); son katman 7 sınıf için yenilenir."""
    model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V2 if onegitimli else None)
    model.classifier[1] = nn.Linear(model.last_channel, len(o.SINIFLAR))
    return model


def hazirla(x, egitim=False):
    """uint8 [B,64,64,3] GPU tensörü -> normalize float [B,3,128,128].
    Eğitimde basit çoğaltma: rastgele çevirme ve transpoz (hücrenin yönü sınıfını değiştirmez)
    ile hafif parlaklık/kontrast değişimi."""
    x = x.permute(0, 3, 1, 2).float() / 255
    if egitim:
        B = x.shape[0]

        def yazi_tura():  # her örnek için ayrı rastgele karar
            return torch.rand(B, 1, 1, 1, device=x.device) < 0.5

        x = torch.where(yazi_tura(), x.flip(3), x)          # yatay çevirme
        x = torch.where(yazi_tura(), x.flip(2), x)          # dikey çevirme
        x = torch.where(yazi_tura(), x.transpose(2, 3), x)  # transpoz: çevirmelerle birlikte 8 yön
        kontrast = 0.85 + 0.3 * torch.rand(B, 1, 1, 1, device=x.device)
        parlaklik = 0.85 + 0.3 * torch.rand(B, 1, 1, 1, device=x.device)
        ort = x.mean(dim=(1, 2, 3), keepdim=True)
        x = (((x - ort) * kontrast + ort) * parlaklik).clamp(0, 1)
    x = F.interpolate(x, size=(GIRIS, GIRIS), mode="bilinear", align_corners=False)
    return (x - ORT.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def tahmin_et(model, X, batch=512):
    """uint8 GPU tensöründeki kesitler için logit'leri döndürür (değerlendirme modu, float16)."""
    model.eval()
    cikti = []
    for i in range(0, len(X), batch):
        with torch.autocast("cuda", dtype=torch.float16):
            cikti.append(model(hazirla(X[i:i + batch])).float())
    return torch.cat(cikti) if cikti else torch.empty(0, len(o.SINIFLAR), device=X.device)


def model_yukle(cihaz="cuda"):
    """Kaydedilmiş en iyi modeli yükler (uçtan uca sistem bunu kullanır)."""
    model = model_olustur(onegitimli=False)
    model.load_state_dict(torch.load(MODEL_YOLU, map_location=cihaz)["model"])
    return model.to(cihaz).eval()


def egri_ciz(g, en_iyi_epok, yol):
    """Eğitim ve doğrulama kaybı / doğruluğu grafiği."""
    plt.rcParams["font.family"] = ["Segoe UI", "DejaVu Sans"]
    fig, eksenler = plt.subplots(1, 2, figsize=(12, 4.6), facecolor="#fcfcfb")
    for ax, sutun, baslik in zip(eksenler, ("kayip", "acc"), ("Kayıp (cross-entropy)", "Doğruluk (accuracy)")):
        for ad, onek, renk in (("Eğitim", "egitim_", "#2a78d6"), ("Doğrulama", "dogrulama_", "#eb6834")):
            ax.plot(g.epok, g[onek + sutun], color=renk, linewidth=2, marker="o", markersize=4, label=ad)
        ax.axvline(en_iyi_epok, color="#898781", linestyle="--", linewidth=1)
        ax.annotate(f"en iyi epok ({en_iyi_epok})", (en_iyi_epok, 0.5), xycoords=("data", "axes fraction"),
                    xytext=(-6, 0), textcoords="offset points", ha="right", fontsize=9, color="#52514e")
        ax.set_title(baslik, fontsize=11, loc="left")
        ax.set_xlabel("Epok", color="#52514e")
        ax.set_xticks(g.epok)
        ax.set_facecolor("#fcfcfb")
        ax.grid(color="#e1e0d9", linewidth=0.8)
        ax.tick_params(colors="#52514e", length=0)
        for kenar in ("top", "right"):
            ax.spines[kenar].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("MobileNetV2 eğitim eğrileri", fontsize=13, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(yol, dpi=150)
    plt.close(fig)


def main():
    torch.manual_seed(TOHUM)
    assert torch.cuda.is_available(), "CUDA görünmüyor; GPU kurulumunu kontrol et"
    cihaz = "cuda"
    o.MODEL_KLASOR.mkdir(parents=True, exist_ok=True)
    o.METRIK_KLASOR.mkdir(parents=True, exist_ok=True)

    # Veri: tüm kesitler GPU'ya (uint8), ayrım kesitler.csv'deki 'ayrim' sütunundan
    df, X, y = o.kesit_verisi()
    Xg = torch.from_numpy(np.array(X)).to(cihaz)  # diskten RAM'e kopyala, sonra GPU'ya taşı
    yg = torch.from_numpy(y).to(cihaz)
    i_egt = torch.from_numpy(np.flatnonzero(df.ayrim == "egitim")).to(cihaz)
    i_dog = torch.from_numpy(np.flatnonzero(df.ayrim == "dogrulama")).to(cihaz)
    X_dog, y_dog = Xg[i_dog], yg[i_dog]
    print(f"Eğitim {len(i_egt)} / doğrulama {len(i_dog)} kesit | GPU: {torch.cuda.get_device_name(0)}", flush=True)

    model = model_olustur().to(cihaz)
    adim = len(i_egt) // BATCH  # son eksik batch atılır
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    zamanlayici = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOK * adim, pct_start=0.1)
    olcekleyici = torch.amp.GradScaler("cuda")  # float16'da küçük gradyanların kaybolmasını önler
    kayip_f = nn.CrossEntropyLoss()

    gecmis, en_iyi_acc, en_iyi_epok = [], -1.0, 0
    for epok in range(1, EPOK + 1):
        t = time.time()
        model.train()
        sira = i_egt[torch.randperm(len(i_egt), device=cihaz)]
        top_kayip = torch.zeros((), device=cihaz)
        top_dogru = torch.zeros((), device=cihaz)
        for b in range(adim):
            idx = sira[b * BATCH:(b + 1) * BATCH]
            xb, yb = hazirla(Xg[idx], egitim=True), yg[idx]
            with torch.autocast("cuda", dtype=torch.float16):
                cikti = model(xb)
                kayip = kayip_f(cikti, yb)
            opt.zero_grad(set_to_none=True)
            olcekleyici.scale(kayip).backward()
            olcekleyici.step(opt)
            olcekleyici.update()
            zamanlayici.step()
            top_kayip += kayip.detach() * len(idx)
            top_dogru += (cikti.argmax(1) == yb).sum()
        n = adim * BATCH

        # Doğrulama
        logit = tahmin_et(model, X_dog)
        dog_tahmin = logit.argmax(1)
        m = o.siniflandirma_metrikleri(y_dog.cpu().numpy(), dog_tahmin.cpu().numpy())
        satir = dict(epok=epok, egitim_kayip=top_kayip.item() / n, egitim_acc=top_dogru.item() / n,
                     dogrulama_kayip=F.cross_entropy(logit, y_dog).item(), dogrulama_acc=m["accuracy"],
                     dogrulama_macro_f1=m["macro_f1"], sure_sn=time.time() - t)
        gecmis.append(satir)
        if m["accuracy"] > en_iyi_acc:  # en iyi modeli sakla
            en_iyi_acc, en_iyi_epok = m["accuracy"], epok
            torch.save({"model": model.state_dict(), "epok": epok, "siniflar": o.SINIFLAR, "giris": GIRIS},
                       MODEL_YOLU)
        print(f"Epok {epok:2d} | eğitim kayıp {satir['egitim_kayip']:.4f} acc {satir['egitim_acc']:.4f} | "
              f"doğrulama kayıp {satir['dogrulama_kayip']:.4f} acc {satir['dogrulama_acc']:.4f} "
              f"F1 {satir['dogrulama_macro_f1']:.4f} | {satir['sure_sn']:.0f} sn"
              f"{'  *' if epok == en_iyi_epok else ''}", flush=True)

    # En iyi modelle son değerlendirme
    g = pd.DataFrame(gecmis)
    g.round(5).to_csv(o.METRIK_KLASOR / "cnn_gecmis.csv", index=False)
    model = model_yukle(cihaz)
    tahmin = tahmin_et(model, X_dog).argmax(1).cpu().numpy()
    m = o.siniflandirma_metrikleri(y_dog.cpu().numpy(), tahmin)
    m.update(model="MobileNetV2 (transfer öğrenme)", en_iyi_epok=en_iyi_epok, epok=EPOK, giris=GIRIS,
             batch=BATCH, egitim_suresi_sn=round(float(g.sure_sn.sum()), 1),
             tepe_vram_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20))
    (o.METRIK_KLASOR / "cnn_dogrulama.json").write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    egri_ciz(g, en_iyi_epok, o.SEKIL_KLASOR / "cnn_egitim_egrileri.png")
    o.karisiklik_ciz(m["karisiklik"], f"MobileNetV2: doğrulama seti  |  accuracy {m['accuracy']:.3f}, "
                     f"makro F1 {m['macro_f1']:.3f}", o.SEKIL_KLASOR / "karisiklik_cnn.png")
    print(f"\nEn iyi epok {en_iyi_epok}: accuracy {m['accuracy']:.4f}, makro F1 {m['macro_f1']:.4f} | "
          f"toplam eğitim {g.sure_sn.sum():.0f} sn | tepe VRAM {m['tepe_vram_mb']} MB")
    print(pd.DataFrame(m["sinif"]).T.round(3).to_string())


if __name__ == "__main__":
    main()
