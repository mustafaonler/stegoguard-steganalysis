"""Adım 4 – Modeli eğitir ve DAHA ÖNCE GÖRMEDİĞİ görsellerde test eder.

Kurallar:
  • Aile bölünmez: bir temiz görsel ve onun bütün enfekte kopyaları ya eğitimde ya testte.
  • Denge: her ailenin temiz görseli kendi enfekte kopyasıyla eşleşir (eşit sayıda örnek).
  • Model test sırasında tek tek görsellere bakar (kör analiz); çiftleri bilmez.

Deneyler:
  1) Yük başına ayrı model  → "Hangi yük boyutundan itibaren yakalayabiliyoruz?"
  2) Karma model (tüm yükler) → gerçek kullanım için kaydedilen model

  python lab/train_eval.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stegoguard.classifier import EnsembleFLD, evaluate  # noqa: E402
from stegoguard.features import extract_file, feature_names  # noqa: E402

PAYLOADS = [128, 256, 512, 1024, 2048]
MODEL_PATH = ROOT / "models/steghide_ensemble.npz"


def pairs(d, fams, payload):
    """Verilen ailelerden (temiz, enfekte@yük) çiftlerini döndürür."""
    sel_s = np.isin(d["cover"], fams) & (d["label"] == 1) & (d["payload"] == payload)
    have = np.unique(d["cover"][sel_s])                      # bu yükte enfekte kopyası olanlar
    sel_c = np.isin(d["cover"], have) & (d["label"] == 0)
    idx = np.concatenate([np.flatnonzero(sel_c), np.flatnonzero(sel_s)])
    return d["X"][idx], d["label"][idx]


def row(name, n_test, m):
    return (f" {name:<14}{n_test:>8}   %{100 * m['accuracy']:>5.1f}   %{100 * m['detection_rate']:>5.1f}"
            f"   %{100 * m['false_alarm_rate']:>5.1f}   {m['auc']:.3f}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = dict(np.load(ROOT / "datasets/features/steghide.npz"))
    fams = np.unique(d["cover"])
    rng = np.random.default_rng(2026)
    rng.shuffle(fams)
    n_tr = int(0.7 * fams.size)
    tr, te = fams[:n_tr], fams[n_tr:]
    print(f"Aileler: {fams.size} temiz görsel → eğitim {tr.size}, test {te.size} (aileler bölünmeden)\n")

    hdr = (f" {'yük':<14}{'test örn.':>8}   {'doğruluk':>7}  {'tespit':>7}  {'yanlış al.':>9}  AUC")
    print("1) Her yük boyutu için ayrı model")
    print(hdr)
    for p in PAYLOADS:
        Xtr, ytr = pairs(d, tr, p)
        Xte, yte = pairs(d, te, p)
        m = evaluate(EnsembleFLD(seed=p).fit(Xtr, ytr).votes(Xte), yte)
        print(row(f"{p} bayt", yte.size, m))

    # Karma model: her eğitim ailesi = temiz + rastgele BİR enfekte kopyası (denge için)
    print("\n2) Karma model (tüm yükler birlikte eğitildi) – kaydedilen model")
    idx = []
    for f in tr:
        c = np.flatnonzero((d["cover"] == f) & (d["label"] == 0))
        s = np.flatnonzero((d["cover"] == f) & (d["label"] == 1))
        idx += [c[0], rng.choice(s)]
    idx = np.array(idx)
    model = EnsembleFLD(seed=1).fit(d["X"][idx], d["label"][idx])
    model.save(MODEL_PATH)
    print(hdr)
    for p in PAYLOADS:
        Xte, yte = pairs(d, te, p)
        print(row(f"{p} bayt", yte.size, evaluate(model.votes(Xte), yte)))

    # Hangi özellikler temiz/enfekte arasında en çok kaymış? (Cohen's d, en büyük yükte)
    X0 = d["X"][np.isin(d["cover"], d["cover"][d["payload"] == 2048]) & (d["label"] == 0)]
    X1 = d["X"][d["payload"] == 2048]
    sd = np.sqrt((X0.var(0) + X1.var(0)) / 2) + 1e-12
    eff = (X1.mean(0) - X0.mean(0)) / sd
    names = feature_names()
    print("\n En çok kayan 5 özellik (2048 bayt, temiz → enfekte):")
    for i in np.argsort(-np.abs(eff))[:5]:
        print(f"   {names[i]:<34} temiz {X0[:, i].mean():.4f} → enfekte {X1[:, i].mean():.4f}"
              f"  (etki büyüklüğü {eff[i]:+.2f})")

    print(f"\n Model kaydedildi → {MODEL_PATH}")
    print("\n3) Kali'de ürettiğiniz gerçek örnek (dikkat: renkli, kalite 72 – eğitim verisi gri, kalite 75)")
    for f in ["veriler/images(sifresiz).jpeg", "veriler/images.jpeg"]:
        v = model.votes(extract_file(ROOT / f))[0]
        print(f"   {f:<32} enfekte oyu: %{100 * v:.0f}  → {'ENFEKTE' if v > 0.5 else 'TEMİZ'}")


if __name__ == "__main__":
    main()
