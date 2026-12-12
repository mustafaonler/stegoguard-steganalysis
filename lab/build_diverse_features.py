"""Adım 9 – Çeşitlendirilmiş veri setinin özellikleri.

Her temiz görsel için:
  • kendi özellikleri                                   (label 0)
  • JSteg / ±1 / F5 simülasyonları × 3 oran (Y kanalında)  (label 1)
  • steghide çıktıları × 3 oran (Docker'da üretilen dosyalar) (label 1)
Oran = bpnzac: sıfır-dışı AC katsayısı başına gömülen bit (görsel kapasitesine göre yük).

  python lab/build_diverse_features.py                      # Markov 648 → diverse.npz
  python lab/build_diverse_features.py --features cc1368   # kalibre    → diverse_cc1368.npz
  (X, label, family, kind, algo, rate, split, path)
"""
import argparse
import csv
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lab")]
from simulators import ALGORITHMS, CapacityError  # noqa: E402
from stegoguard.features import FEATURE_SETS  # noqa: E402
from stegoguard.jpeg_parser import parse_jpeg  # noqa: E402

RATES = {"r005": 0.05, "r010": 0.10, "r020": 0.20}


def process_cover(path: str, fs: str) -> list:
    """(özellikler, algoritma, oran) listesi: temiz + simülasyonlar."""
    y = parse_jpeg((ROOT / path).read_bytes()).components[0]
    c, q, feat = y.coeffs, y.quant, FEATURE_SETS[fs]
    nz = int((c.reshape(-1, 64)[:, 1:] != 0).sum())
    out = [(feat(c, q), "cover", 0.0)]
    for algo, fn in ALGORITHMS.items():
        for rate in RATES.values():
            rng = np.random.default_rng(zlib.crc32(f"{path}|{algo}|{rate}".encode()))
            try:
                out.append((feat(fn(c, max(16, int(rate * nz / 8)), rng), q), algo, rate))
            except CapacityError:
                pass
    return out


def process_stego(path: str, fs: str):
    y = parse_jpeg((ROOT / path).read_bytes()).components[0]
    return FEATURE_SETS[fs](y.coeffs, y.quant)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="markov648", choices=list(FEATURE_SETS))
    ap.add_argument("--kinds", default="", help="yalnız bu türler (virgülle), ör. high_quality")
    ap.add_argument("--suffix", default="", help="çıktı adına ek, ör. _hq")
    ap.add_argument("--path-prefix", default="", help="yalnız bu yolla başlayan görseller")
    ap.add_argument("--part", default="all", choices=["all", "covers", "stego"],
                    help="covers: temiz + simülasyonlar, stego: yalnız steghide çıktıları")
    a = ap.parse_args()
    fs = a.features
    covers = list(csv.DictReader(open(ROOT / "datasets/diverse/covers.csv", encoding="utf-8")))
    if a.kinds:
        covers = [r for r in covers if r["kind"] in a.kinds.split(",")]
    if a.path_prefix:
        covers = [r for r in covers if r["path"].startswith(a.path_prefix)]
    meta = {r["path"]: r for r in covers}
    jobs, res = {}, []
    for jf in sorted((ROOT / "datasets/diverse").glob("steghide_jobs*.csv")):     # ana + ek iş listeleri
        for line in open(jf, encoding="utf-8"):
            cover, out, _ = line.strip().split(",")
            jobs[out] = cover
    for rf in sorted((ROOT / "datasets/diverse").glob("steghide_results*.csv")):
        res += list(csv.DictReader(open(rf, encoding="utf-8")))
    stego_ok = [r["out"] for r in res if r["status"] == "ok" and jobs.get(r["out"]) in meta]
    if a.part == "stego":
        covers = []
    if a.part == "covers":
        stego_ok = []
    print(f"{len(covers)} temiz görsel (+9 simülasyon her biri) ve {len(stego_ok)} steghide çıktısı işleniyor...")

    t0 = time.time()
    X, rows = [], []
    with ProcessPoolExecutor() as ex:
        for i, (r, items) in enumerate(zip(covers, ex.map(partial(process_cover, fs=fs), [r["path"] for r in covers])), 1):
            for f, algo, rate in items:
                X.append(f)
                rows.append((int(algo != "cover"), r["family"], r["kind"], algo, rate, r["split"], r["path"]))
            if i % 200 == 0:
                print(f"  temiz + simülasyon {i}/{len(covers)} ({time.time() - t0:.0f} sn)", flush=True)
        for i, (p, f) in enumerate(zip(stego_ok, ex.map(partial(process_stego, fs=fs), stego_ok, chunksize=8)), 1):
            r = meta[jobs[p]]
            X.append(f)
            rows.append((1, r["family"], r["kind"], "steghide", RATES[Path(p).parent.name], r["split"], p))
            if i % 500 == 0:
                print(f"  steghide {i}/{len(stego_ok)} ({time.time() - t0:.0f} sn)", flush=True)

    cols = list(zip(*rows))
    out = ROOT / ("datasets/features/diverse" + ("" if fs == "markov648" else f"_{fs}") + a.suffix + ".npz")
    np.savez_compressed(out, X=np.array(X), label=np.array(cols[0]), family=np.array(cols[1]),
                        kind=np.array(cols[2]), algo=np.array(cols[3]), rate=np.array(cols[4]),
                        split=np.array(cols[5]), path=np.array(cols[6]))
    print(f"Bitti: {len(X)} örnek ({time.time() - t0:.0f} sn) → {out}")


if __name__ == "__main__":
    main()
