"""Adım 10 – Çeşitlendirilmiş veriyle yeniden eğitim ve eski modellerle karşılaştırma.

Yeni modeller:
  models/steghide_diverse.npz   – yalnızca steghide, çeşitli temiz görsellerle
  models/universal_diverse.npz  – steghide + JSteg + ±1 + F5, çeşitli temiz görsellerle
Hepsi AYNI test görsellerinde (eğitimde hiç görülmemiş aileler) ölçülür.

  python lab/train_diverse.py
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stegoguard.classifier import EnsembleFLD  # noqa: E402
from stegoguard.features import extract_file  # noqa: E402

KINDS = ["single", "double", "resize", "double_resize", "camera", "web", "whatsapp_sim"]
KIND_TR = {"single": "tek sıkıştırma", "double": "çift sıkıştırma", "resize": "küçültülmüş",
           "double_resize": "küçült+çift sık.", "camera": "kamera orijinali", "web": "web kopyası",
           "whatsapp_sim": "WhatsApp benzeri"}
ALGOS = ["steghide", "jsteg", "pm1", "f5"]
RATES = [0.05, 0.10, 0.20]


def training_set(d, algos, rng):
    """Her eğitim görseli: her algoritmadan rastgele oranlı BİR enfekte kopya + aynı sayıda temiz kopya."""
    tr = d["split"] == "train"
    by_path = {}
    for i in np.flatnonzero(tr & (d["label"] == 1) & np.isin(d["algo"], algos)):
        by_path.setdefault((d["path_cover"][i], d["algo"][i]), []).append(i)
    idx = []
    for c in np.flatnonzero(tr & (d["label"] == 0)):
        for a in algos:
            s = by_path.get((d["path"][c], a))
            if s:
                idx += [c, rng.choice(s)]
    idx = np.array(idx)
    return d["X"][idx], d["label"][idx]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    d = dict(np.load(ROOT / "datasets/features/diverse.npz"))
    # steghide örneklerinin "path"i stego dosyasıdır; hangi temiz görselden geldiğini aile+tür verir.
    cover_of = {(f, k): p for f, k, p, l in zip(d["family"], d["kind"], d["path"], d["label"]) if l == 0}
    d["path_cover"] = np.array([cover_of[(f, k)] for f, k in zip(d["family"], d["kind"])])
    print(f"Toplam {len(d['X'])} örnek; eğitim {int((d['split'] == 'train').sum())}, "
          f"test {int((d['split'] == 'test').sum())}")

    rng = np.random.default_rng(3)
    models = {
        "eski steghide": EnsembleFLD.load(ROOT / "models/steghide_ensemble.npz"),
        "eski evrensel": EnsembleFLD.load(ROOT / "models/universal_ensemble.npz"),
    }
    print("Yeni modeller eğitiliyor...")
    models["YENİ steghide"] = EnsembleFLD(seed=11).fit(*training_set(d, ["steghide"], rng))
    models["YENİ evrensel"] = EnsembleFLD(seed=12).fit(*training_set(d, ALGOS, rng))
    models["YENİ steghide"].save(ROOT / "models/steghide_diverse.npz")
    models["YENİ evrensel"].save(ROOT / "models/universal_diverse.npz")

    te = d["split"] == "test"
    votes = {k: m.votes(d["X"][te]) for k, m in models.items()}
    T = {k: d[k][te] for k in ("label", "kind", "algo", "rate")}

    hdr = f" {'':<20}" + "".join(f"{k:>15}" for k in models)
    print("\n1) TEMİZ test görsellerinde YANLIŞ ALARM (eşik %50; düşük = iyi)")
    print(hdr)
    for kind in KINDS:
        m = (T["label"] == 0) & (T["kind"] == kind)
        print(f" {KIND_TR[kind]:<20}" + "".join(
            f"{'%' + format(100 * (v[m] > 0.5).mean(), '.0f'):>15}" for v in votes.values()) + f"   (n={m.sum()})")
    m0 = T["label"] == 0
    print(f" {'ORTALAMA (türler)':<20}" + "".join(
        f"{'%' + format(100 * np.mean([(v[m0 & (T['kind'] == k)] > 0.5).mean() for k in KINDS]), '.0f'):>15}"
        for v in votes.values()))

    print("\n2) ENFEKTE test görsellerinde TESPİT ORANI (eşik %50; yüksek = iyi)")
    print(hdr)
    for a in ALGOS:
        for r in RATES:
            m = (T["algo"] == a) & np.isclose(T["rate"], r)
            name = f"{a} {r:.2f} bpnzac"
            print(f" {name:<20}" + "".join(
                f"{'%' + format(100 * (v[m] > 0.5).mean(), '.0f'):>15}" for v in votes.values()))

    print("\n3) Eşik ayarı – YENİ evrensel model (yanlış alarm ↔ tespit dengesi)")
    v = votes["YENİ evrensel"]
    print(f" {'eşik':<8}{'ort. yanlış alarm':>18}{'steghide 0.10':>15}{'steghide 0.20':>15}{'tüm alg. 0.20':>15}")
    for thr in (0.5, 0.6, 0.7, 0.8):
        fa = np.mean([(v[m0 & (T['kind'] == k)] > thr).mean() for k in KINDS])
        s10 = (v[(T["algo"] == "steghide") & np.isclose(T["rate"], 0.10)] > thr).mean()
        s20 = (v[(T["algo"] == "steghide") & np.isclose(T["rate"], 0.20)] > thr).mean()
        a20 = (v[(T["label"] == 1) & np.isclose(T["rate"], 0.20)] > thr).mean()
        print(f" %{100 * thr:<7.0f}{'%' + format(100 * fa, '.0f'):>18}{'%' + format(100 * s10, '.0f'):>15}"
              f"{'%' + format(100 * s20, '.0f'):>15}{'%' + format(100 * a20, '.0f'):>15}")

    print("\n4) Kali'deki gerçek örnek (steghide, ~0.15 bpnzac)")
    for f in ["veriler/images(sifresiz).jpeg", "veriler/images.jpeg"]:
        x = extract_file(ROOT / f)
        print(f"   {f:<32}" + "".join(f"  {k}: %{100 * m.votes(x)[0]:.0f}" for k, m in models.items()))
    print("\nModeller kaydedildi → models/steghide_diverse.npz, models/universal_diverse.npz")


if __name__ == "__main__":
    main()
