"""Adım 3 – Veri setindeki her JPEG için 648 boyutlu özellik vektörünü hesaplar ve kaydeder.

  python lab/build_features.py
  → datasets/features/steghide.npz
     X        (örnek sayısı, 648)  özellikler
     label    0 = temiz, 1 = enfekte
     cover    hangi temiz görselden geldiği ("aile" kimliği; eğitim/test ayrımında kullanılır)
     payload  gömülen bayt (temizde 0)
     path     dosya yolu
"""
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stegoguard.features import N_FEATURES, extract_file  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    covers = ROOT / "datasets/covers"
    stego = ROOT / "datasets/stego/steghide"
    items = []   # (yol, etiket, aile, yük)
    with open(covers / "manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            items.append((covers / r["file"], 0, r["file"], 0))
    with open(stego / "manifest.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["status"] == "ok":
                items.append((stego / r["file"], 1, r["cover"], int(r["payload_bytes"])))
    print(f"{len(items)} görsel için {N_FEATURES} özellik hesaplanıyor...")
    t0 = time.time()
    with ProcessPoolExecutor() as ex:
        X = np.array(list(ex.map(extract_file, [str(p) for p, *_ in items], chunksize=16)))
    out = ROOT / "datasets/features/steghide.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, X=X,
                        label=np.array([i[1] for i in items]),
                        cover=np.array([i[2] for i in items]),
                        payload=np.array([i[3] for i in items]),
                        path=np.array([str(i[0].relative_to(ROOT)) for i in items]))
    print(f"Bitti ({time.time() - t0:.0f} sn) → {out}")


if __name__ == "__main__":
    main()
