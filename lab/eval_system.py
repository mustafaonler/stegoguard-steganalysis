"""Adım 12 – Aracın BÜTÜNÜNÜN ölçümü: ML modeli + istatistiksel DCT testleri birlikte.

`python -m stegoguard blind` bir JPEG için şu göstergelerden herhangi biri "yüksek" ise
YÜKSEK ŞÜPHE der: DCT ki-kare, DCT kayan ki-kare, çift dengesizlik indeksi (PII), ML modeli.
Bu betik aynı kararı test görsellerinde (eğitimde hiç görülmemiş aileler) yeniden üretir:
  • temiz görseller (7 tür)
  • steghide çıktıları (Docker'da üretilmiş dosyalar)
  • JSteg / ±1 / F5 simülasyonları (build_diverse_features.py ile AYNI tohumlar)

  python lab/eval_system.py
  → datasets/features/system_eval.npz (sonraki adımlar için gösterge değerleri)
"""
import csv
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lab")]
from simulators import ALGORITHMS, CapacityError  # noqa: E402
from stegoguard.blind import MODELS_DIR, dct_tests  # noqa: E402
from stegoguard.classifier import EnsembleFLD  # noqa: E402
from stegoguard.jpeg_parser import parse_jpeg  # noqa: E402
from train_diverse import ALGOS, KIND_TR, KINDS, RATES  # noqa: E402

MODEL_PATH = MODELS_DIR / "steghide_diverse.npz"   # bu rapor eski tek-model sistemi değerlendirir

TAGS = {0.05: "r005", 0.10: "r010", 0.20: "r020"}
HAND = ["DCT ki-kare (JSteg tipi)", "DCT kayan ki-kare", "Çift dengesizlik indeksi (gözlenen/kalibre)"]


def hand_levels(jd) -> list:
    """El yapımı DCT testlerinin her biri 'yüksek' mi? (sırası HAND ile aynı)"""
    _, ind = dct_tests(jd, None)
    lv = {i["test"]: i["level"] == "high" for i in ind}
    return [lv.get(t, False) for t in HAND]


def eval_cover(path: str) -> list:
    jd = parse_jpeg((ROOT / path).read_bytes())
    y = jd.components[0]
    c = y.coeffs
    nz = int((c.reshape(-1, 64)[:, 1:] != 0).sum())
    out = [(path, "cover", 0.0, hand_levels(jd))]
    for algo, fn in ALGORITHMS.items():
        for rate in RATES:
            rng = np.random.default_rng(zlib.crc32(f"{path}|{algo}|{rate}".encode()))
            try:
                y.coeffs = fn(c, max(16, int(rate * nz / 8)), rng)
            except CapacityError:
                continue
            out.append((path, algo, rate, hand_levels(jd)))
    y.coeffs = c
    for rate, tag in TAGS.items():
        f = ROOT / f"datasets/diverse/stego/steghide/{tag}/{Path(path).stem}_steghide_{tag}.jpg"
        if f.exists():
            out.append((path, "steghide", rate, hand_levels(parse_jpeg(f.read_bytes()))))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    covers = [r for r in csv.DictReader(open(ROOT / "datasets/diverse/covers.csv", encoding="utf-8"))
              if r["split"] == "test"]
    kind_of = {r["path"]: r["kind"] for r in covers}
    print(f"{len(covers)} test görseli (+ steghide ve simülasyonları) değerlendiriliyor...")
    t0, rows = time.time(), []
    with ProcessPoolExecutor() as ex:
        for i, r in enumerate(ex.map(eval_cover, [r["path"] for r in covers]), 1):
            rows += r
            if i % 50 == 0:
                print(f"  {i}/{len(covers)} ({time.time() - t0:.0f} sn)", flush=True)

    # ML oyları: build_diverse_features.py'nin hesapladığı özelliklerden (aynı örnekler)
    d = dict(np.load(ROOT / "datasets/features/diverse.npz"))
    cover_of = {(f, k): p for f, k, p, l in zip(d["family"], d["kind"], d["path"], d["label"]) if l == 0}
    keys = [(cover_of[(f, k)], a, round(float(r), 2)) for f, k, a, r in zip(d["family"], d["kind"], d["algo"], d["rate"])]
    idx = {k: i for i, k in enumerate(keys)}
    sel = np.array([idx[(p, a, round(r, 2))] for p, a, r, _ in rows])
    vote = EnsembleFLD.load(MODEL_PATH).votes(d["X"][sel])

    algo = np.array([r[1] for r in rows])
    rate = np.array([r[2] for r in rows])
    kind = np.array([kind_of[r[0]] for r in rows])
    hand = np.array([r[3] for r in rows])
    np.savez_compressed(ROOT / "datasets/features/system_eval.npz", path=np.array([r[0] for r in rows]),
                        algo=algo, rate=rate, kind=kind, hand=hand, vote=vote, hand_names=np.array(HAND))

    systems = {"yalnız ML": vote >= 0.5, "yalnız testler": hand.any(axis=1),
               "ARAÇ (ikisi birden)": (vote >= 0.5) | hand.any(axis=1)}

    def pct(x):
        return "%" + format(100 * x, ".0f")

    hdr = f" {'':<20}" + "".join(f"{k:>21}" for k in systems)
    clean = algo == "cover"
    print(f"\nYANLIŞ ALARM – temiz test görselleri ({time.time() - t0:.0f} sn)")
    print(hdr)
    for k in KINDS:
        m = clean & (kind == k)
        print(f" {KIND_TR[k]:<20}" + "".join(f"{pct(s[m].mean()):>21}" for s in systems.values()) + f"  (n={m.sum()})")
    print(f" {'ORTALAMA (türler)':<20}" + "".join(
        f"{pct(np.mean([s[clean & (kind == k)].mean() for k in KINDS])):>21}" for s in systems.values()))

    print("\nTESPİT ORANI – enfekte test görselleri")
    print(hdr)
    for a in ALGOS:
        for r in RATES:
            m = (algo == a) & np.isclose(rate, r)
            print(f" {a + f' {r:.2f}':<20}" + "".join(f"{pct(s[m].mean()):>21}" for s in systems.values()))
    print("\nHangi el yapımı test neyi yakaladı (0.20 oranında):")
    for a in ALGOS:
        m = (algo == a) & np.isclose(rate, 0.20)
        print(f"   {a:<9}" + "  ".join(f"{n.split(' (')[0]}: {pct(hand[m, j].mean())}" for j, n in enumerate(HAND)))


if __name__ == "__main__":
    main()
