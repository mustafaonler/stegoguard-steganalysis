"""Doğrulama verisi üretici: kontrollü uzamsal LSB gömmesi.

Kör analiz modülünü "cevabı bilinen" örneklerle sınamak için, verilen kapak görüntüsünden
kayıpsız PNG örnekler üretir. Yük olarak os.urandom kullanılır: şifreli (AES) bir yükün
bit istatistiği rastgele veriden ayırt edilemez.

  python lab/make_lsb_samples.py kapak.jpg -o lab/samples
  -> cover.png, stego_seq_r10.png, stego_seq_r50.png, stego_rand_r50.png, stego_seq_r100.png ...
"""
import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stegoguard.io_utils import load_pixels, save_image  # noqa: E402


def embed(cover: np.ndarray, rate: float, sequential: bool, seed: int = 0,
          payload_seed: int | None = None) -> np.ndarray:
    flat = cover.reshape(-1).copy()
    n = int(flat.size * rate)
    raw = (os.urandom((n + 7) // 8) if payload_seed is None
           else np.random.default_rng(payload_seed).bytes((n + 7) // 8))
    bits = np.unpackbits(np.frombuffer(raw, np.uint8))[:n]
    idx = np.arange(n) if sequential else np.random.default_rng(seed).choice(flat.size, n, replace=False)
    flat[idx] = (flat[idx] & 0xFE) | bits      # LSB değiştirme (LSB replacement)
    return flat.reshape(cover.shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cover")
    ap.add_argument("-o", "--out", default="lab/samples")
    ap.add_argument("--rates", default="0.05,0.1,0.5,1.0")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cover = load_pixels(Path(a.cover).read_bytes())
    if cover.ndim == 3 and cover.shape[2] == 4:
        cover = cv2.cvtColor(cover, cv2.COLOR_BGRA2BGR)
    out = Path(a.out)
    save_image(out / "cover.png", cover)
    for r in (float(x) for x in a.rates.split(",")):
        tag = f"r{int(round(r * 100)):02d}"
        save_image(out / f"stego_seq_{tag}.png", embed(cover, r, True))
        save_image(out / f"stego_rand_{tag}.png", embed(cover, r, False))
    print(f"Örnekler yazıldı: {out.resolve()}")


if __name__ == "__main__":
    main()
