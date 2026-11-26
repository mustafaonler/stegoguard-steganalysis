"""Adım 3b – Simüle edilmiş algoritmalar (JSteg, ±1, F5) için özellik vektörleri.

Her temiz görselin DCT katsayılarına her algoritmayla, her yük boyutunda gömme yapılır ve
648 Markov özelliği doğrudan değiştirilmiş katsayılardan hesaplanır (dosya yazmaya gerek yok).

  python lab/build_sim_features.py
  → datasets/features/simulated.npz   (X, label=1, cover, payload, algo)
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
from stegoguard.features import markov_features  # noqa: E402
from stegoguard.jpeg_parser import parse_jpeg  # noqa: E402

PAYLOADS = [128, 256, 512, 1024, 2048]


def process_cover(name: str) -> list:
    c = parse_jpeg((ROOT / "datasets/covers" / name).read_bytes()).components[0].coeffs
    rows = []
    for algo, fn in ALGORITHMS.items():
        for p in PAYLOADS:
            # Her (görsel, algoritma, yük) için farklı ama tekrarlanabilir "parola"
            rng = np.random.default_rng(zlib.crc32(f"{name}|{algo}|{p}".encode()))
            try:
                rows.append((markov_features(fn(c, p, rng)), name, p, algo))
            except CapacityError:
                pass
    return rows


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    with open(ROOT / "datasets/covers/manifest.csv", encoding="utf-8") as f:
        names = [r["file"] for r in csv.DictReader(f)]
    print(f"{len(names)} görsel × {len(ALGORITHMS)} algoritma × {len(PAYLOADS)} yük simüle ediliyor...")
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor() as ex:
        for i, r in enumerate(ex.map(process_cover, names, chunksize=4), 1):
            rows += r
            if i % 100 == 0:
                print(f"  {i}/{len(names)}  ({time.time() - t0:.0f} sn)")
    algo = np.array([r[3] for r in rows])
    payload = np.array([r[2] for r in rows])
    out = ROOT / "datasets/features/simulated.npz"
    np.savez_compressed(out, X=np.array([r[0] for r in rows]), label=np.ones(len(rows), int),
                        cover=np.array([r[1] for r in rows]), payload=payload, algo=algo)
    print(f"Bitti ({time.time() - t0:.0f} sn) → {out}")
    for a in ALGORITHMS:
        counts = [int(((algo == a) & (payload == p)).sum()) for p in PAYLOADS]
        print(f"  {a:<6}" + "  ".join(f"{p}B:{n}" for p, n in zip(PAYLOADS, counts)))


if __name__ == "__main__":
    main()
