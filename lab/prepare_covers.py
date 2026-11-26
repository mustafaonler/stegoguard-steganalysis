"""Adım 1 – Temiz (cover) veri setini hazırlar.

BOSSbase 1.01: 10.000 adet 512x512, gri tonlamalı, hiç sıkıştırılmamış (PGM) fotoğraf.
Bu betik kaynaktan (fetch_bossbase_subset.py'nin indirdiği klasör ya da tam ZIP) rastgele
N görsel seçer ve hepsini AYNI kalitede JPEG'e çevirir. Böylece temiz ve enfekte görseller
arasındaki tek fark gömme olur.

  python lab/prepare_covers.py --n 500 --quality 75

Çıktı:
  datasets/covers/boss_XXXXX.jpg
  datasets/covers/manifest.csv   (dosya, kaynak, kalite, sıfır-dışı AC katsayı sayısı)
"""
import argparse
import csv
import random
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stegoguard.jpeg_parser import parse_jpeg  # noqa: E402


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "datasets/raw/BOSSbase_subset"),
                    help="PGM klasörü veya BOSSbase ZIP dosyası")
    ap.add_argument("--out", default=str(ROOT / "datasets/covers"))
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--quality", type=int, default=75)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = Path(a.src)
    if src.is_dir():
        members = sorted(p.name for p in src.glob("*.pgm"))
        read = lambda m: (src / m).read_bytes()  # noqa: E731
    else:
        z = zipfile.ZipFile(src)
        members = sorted(m for m in z.namelist() if m.lower().endswith(".pgm"))
        read = z.read   # ZIP'i diske açmadan bellekten okur (yol enjeksiyonu riski yok)
    n = min(a.n, len(members))
    print(f"Kaynakta {len(members)} görsel bulundu, {n} tanesi seçiliyor (seed={a.seed}).")
    chosen = random.Random(a.seed).sample(members, n)
    rows = []
    for i, m in enumerate(chosen, 1):
        img = cv2.imdecode(np.frombuffer(read(m), np.uint8), cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"  atlandı (çözülemedi): {m}")
            continue
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
        name = f"boss_{Path(m).stem.zfill(5)}.jpg"
        buf.tofile(str(out / name))
        ac = parse_jpeg(buf.tobytes()).components[0].coeffs.reshape(-1, 64)[:, 1:]
        rows.append({"file": name, "source": m, "quality": a.quality,
                     "nonzero_ac": int((ac != 0).sum())})
        if i % 50 == 0:
            print(f"  {i}/{n}")
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    nz = [r["nonzero_ac"] for r in rows]
    print(f"Tamam: {len(rows)} JPEG → {out}")
    print(f"Sıfır-dışı AC katsayı: ort {np.mean(nz):.0f}, min {min(nz)}, maks {max(nz)}")


if __name__ == "__main__":
    main()
