"""Adım 5 – Evrensellik deneyleri: model, hangi aracın kullanıldığını bilmeden yakalayabilir mi?

  A) Yalnızca steghide ile eğitilmiş model, diğer algoritmaları yakalıyor mu?
  B) Birini dışarıda bırak (leave-one-out): 3 algoritmayla eğit, HİÇ GÖRMEDİĞİ 4.'yü test et.
     → "Bilinmeyen bir araç" senaryosunun dürüst ölçümü.
  C) Evrensel model: 4 algoritmanın hepsiyle eğit → models/universal_ensemble.npz

Test aileleri train_eval.py ile aynıdır (aynı tohum, aileler bölünmez).

  python lab/train_universal.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stegoguard.classifier import EnsembleFLD  # noqa: E402
from stegoguard.features import extract_file  # noqa: E402

PAYLOADS = [128, 256, 512, 1024, 2048]
ALGOS = ["steghide", "jsteg", "pm1", "f5"]
NAMES = {"steghide": "steghide (gerçek)", "jsteg": "JSteg", "pm1": "±1 gömme", "f5": "F5"}
MODEL_PATH = ROOT / "models/universal_ensemble.npz"


def load() -> dict:
    a = dict(np.load(ROOT / "datasets/features/steghide.npz"))
    b = dict(np.load(ROOT / "datasets/features/simulated.npz"))
    algo_a = np.where(a["label"] == 0, "cover", "steghide")
    return {"X": np.vstack([a["X"], b["X"]]),
            "label": np.concatenate([a["label"], b["label"]]),
            "cover": np.concatenate([a["cover"], b["cover"]]),
            "payload": np.concatenate([a["payload"], b["payload"]]),
            "algo": np.concatenate([algo_a, b["algo"]])}


def training_set(d, fams, algos, rng):
    """Her aile: her algoritmadan rastgele yük boyutlu BİR enfekte kopya + aynı sayıda temiz kopya."""
    idx = []
    for f in fams:
        fam = d["cover"] == f
        c = np.flatnonzero(fam & (d["label"] == 0))[0]
        for a in algos:
            s = np.flatnonzero(fam & (d["algo"] == a))
            if s.size:
                idx += [c, rng.choice(s)]
    idx = np.array(idx)
    return d["X"][idx], d["label"][idx]


def report(model, d, te, algos, title):
    cov = np.isin(d["cover"], te) & (d["label"] == 0)
    fa = (model.votes(d["X"][cov]) > 0.5).mean()
    print(f"\n{title}   (yanlış alarm: %{100 * fa:.1f})")
    print(f"   {'algoritma':<20}" + "".join(f"{p:>7}B" for p in PAYLOADS))
    for a in algos:
        cells = []
        for p in PAYLOADS:
            m = np.isin(d["cover"], te) & (d["algo"] == a) & (d["payload"] == p)
            cells.append(f"{'%' + format(100 * (model.votes(d['X'][m]) > 0.5).mean(), '.0f'):>8}"
                         if m.any() else f"{'-':>8}")
        print(f"   {NAMES[a]:<20}" + "".join(cells))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = load()
    fams = np.unique(d["cover"][d["label"] == 0])
    rng = np.random.default_rng(2026)
    rng.shuffle(fams)
    tr, te = fams[:int(0.7 * fams.size)], fams[int(0.7 * fams.size):]
    print(f"Eğitim ailesi {tr.size}, test ailesi {te.size}. Tablodaki sayılar: TESPİT ORANI "
          "(test setindeki enfekte görsellerin yüzde kaçı yakalandı).")

    report(EnsembleFLD.load(ROOT / "models/steghide_ensemble.npz"), d, te, ALGOS,
           "A) Yalnızca steghide ile eğitilmiş model")

    print("\nB) Birini dışarıda bırak: model test edilen algoritmayı eğitimde HİÇ görmedi")
    for held in ALGOS:
        others = [a for a in ALGOS if a != held]
        model = EnsembleFLD(seed=7).fit(*training_set(d, tr, others, np.random.default_rng(1)))
        report(model, d, te, [held], f"   eğitim: {', '.join(NAMES[a] for a in others)}")

    model = EnsembleFLD(seed=7).fit(*training_set(d, tr, ALGOS, np.random.default_rng(1)))
    model.save(MODEL_PATH)
    report(model, d, te, ALGOS, "C) Evrensel model (4 algoritmanın hepsiyle eğitildi)")
    print(f"\n   Model kaydedildi → {MODEL_PATH}")

    print("\nGerçek örnek (Kali, steghide; renkli, kalite 72):")
    for f in ["veriler/images(sifresiz).jpeg", "veriler/images.jpeg"]:
        v = model.votes(extract_file(ROOT / f))[0]
        print(f"   {f:<32} enfekte oy oranı %{100 * v:.0f} → {'ENFEKTE' if v > 0.5 else 'TEMİZ'}")


if __name__ == "__main__":
    main()
