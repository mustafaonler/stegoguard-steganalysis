"""Adım 11 – Kalibre edilmiş özelliklerle (cc1368) eğitim ve 648 özellikli modellerle karşılaştırma.

Aynı veri, aynı eğitim/test ayrımı; tek fark modele verilen bilgi:
  markov648 : görselin kendi Markov özellikleri
  cc1368    : gözlenen + kalibre edilmiş Markov özellikleri ve histogramlar

  python lab/train_calibrated.py
  → models/steghide_cc.npz, models/universal_cc.npz
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lab")]
from stegoguard.classifier import EnsembleFLD  # noqa: E402
from stegoguard.features import extract  # noqa: E402
from train_diverse import ALGOS, KIND_TR, KINDS, RATES, training_set  # noqa: E402


def load(name: str) -> dict:
    d = dict(np.load(ROOT / f"datasets/features/{name}"))
    cover_of = {(f, k): p for f, k, p, l in zip(d["family"], d["kind"], d["path"], d["label"]) if l == 0}
    d["path_cover"] = np.array([cover_of[(f, k)] for f, k in zip(d["family"], d["kind"])])
    return d


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    old, new = load("diverse.npz"), load("diverse_cc1368.npz")
    for k in ("label", "algo", "rate", "split", "path"):          # iki dosya aynı örnekleri içermeli
        assert np.array_equal(old[k], new[k]), f"örnek sırası uyuşmuyor: {k}"
    print(f"{len(new['X'])} örnek, özellik sayısı {old['X'].shape[1]} → {new['X'].shape[1]}")

    models = {
        "steghide 648": EnsembleFLD.load(ROOT / "models/steghide_diverse.npz"),
        "evrensel 648": EnsembleFLD.load(ROOT / "models/universal_diverse.npz"),
    }
    print("Kalibre modeller eğitiliyor...")
    for name, algos, seed in (("steghide CC", ["steghide"], 21), ("evrensel CC", ALGOS, 22)):
        m = EnsembleFLD(subspace=300, seed=seed, feature_set="cc1368")
        models[name] = m.fit(*training_set(new, algos, np.random.default_rng(3)))
    models["steghide CC"].save(ROOT / "models/steghide_cc.npz")
    models["evrensel CC"].save(ROOT / "models/universal_cc.npz")

    te = new["split"] == "test"
    votes = {k: m.votes((new if m.feature_set == "cc1368" else old)["X"][te]) for k, m in models.items()}
    T = {k: new[k][te] for k in ("label", "kind", "algo", "rate")}
    m0 = T["label"] == 0

    def pct(x):
        return "%" + format(100 * x, ".0f")

    hdr = f" {'':<20}" + "".join(f"{k:>14}" for k in models)
    print("\n1) TEMİZ test görsellerinde YANLIŞ ALARM (eşik %50; düşük = iyi)")
    print(hdr)
    for kind in KINDS:
        m = m0 & (T["kind"] == kind)
        print(f" {KIND_TR[kind]:<20}" + "".join(f"{pct((v[m] > 0.5).mean()):>14}" for v in votes.values())
              + f"   (n={m.sum()})")
    print(f" {'ORTALAMA (türler)':<20}" + "".join(
        f"{pct(np.mean([(v[m0 & (T['kind'] == k)] > 0.5).mean() for k in KINDS])):>14}" for v in votes.values()))

    print("\n2) ENFEKTE test görsellerinde TESPİT ORANI (eşik %50; yüksek = iyi)")
    print(hdr)
    for a in ALGOS:
        for r in RATES:
            m = (T["algo"] == a) & np.isclose(T["rate"], r)
            print(f" {a + f' {r:.2f}':<20}" + "".join(f"{pct((v[m] > 0.5).mean()):>14}" for v in votes.values()))

    print("\n3) Kali'deki gerçek örnek (steghide, ~0.15 bpnzac)")
    for f in ["veriler/images(sifresiz).jpeg", "veriler/images.jpeg"]:
        print(f"   {f:<32}" + "".join(f"  {k}: %{100 * m.votes(extract(ROOT / f, m.feature_set))[0]:.0f}"
                                     for k, m in models.items()))
    print("\nModeller kaydedildi → models/steghide_cc.npz, models/universal_cc.npz")


if __name__ == "__main__":
    main()
