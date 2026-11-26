"""Adım 8 – Çeşitlendirilmiş temiz (cover) veri seti: kaynak uyuşmazlığına karşı.

Gerçek dünya testi, modelin "tek sıkıştırılmış, kalite 75" görsellere alıştığını ve çift
sıkıştırılmış görsellere yanlış alarm verdiğini gösterdi (%89). Çözüm: modele temiz
görsellerin gerçek hayattaki çeşitliliğini göstermek.

Her BOSSbase görselinden 2 FARKLI varyant üretilir:
  single         tek sıkıştırma, kalite 70–95
  double         önce kalite 70–98, sonra 70–95 (internetten inmiş görseller gibi)
  resize         %60–90 küçült, sonra sıkıştır
  double_resize  sıkıştır → küçült → tekrar sıkıştır (WhatsApp benzeri)
Wikimedia görselleri (camera / web / whatsapp_sim) aile bazında yarı yarıya eğitim/test'e ayrılır.

  python lab/prepare_diverse_covers.py
  → datasets/diverse/covers/*.jpg, datasets/diverse/covers.csv
     (path, family, kind, q1, q2, scale, nonzero_ac, split)
"""
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stegoguard.jpeg_parser import parse_jpeg  # noqa: E402

OUT = ROOT / "datasets/diverse"
KINDS = ["single", "double", "resize", "double_resize"]


def jpeg(img, q):
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(q)])[1]


def variant(img: np.ndarray, kind: str, rng: random.Random) -> tuple[bytes, dict]:
    q1 = rng.randint(70, 98)
    q2 = rng.choice([q for q in range(70, 96) if q != q1])
    scale = round(rng.uniform(0.6, 0.9), 2)
    if kind == "single":
        return jpeg(img, q2).tobytes(), {"q1": "", "q2": q2, "scale": ""}
    if kind == "resize":
        small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return jpeg(small, q2).tobytes(), {"q1": "", "q2": q2, "scale": scale}
    first = cv2.imdecode(jpeg(img, q1), cv2.IMREAD_GRAYSCALE)
    if kind == "double_resize":
        first = cv2.resize(first, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return jpeg(first, q2).tobytes(), {"q1": q1, "q2": q2, "scale": scale}
    return jpeg(first, q2).tobytes(), {"q1": q1, "q2": q2, "scale": ""}


def nonzero_ac(data: bytes) -> int:
    """Tüm bileşenlerdeki sıfır-dışı AC katsayıları (steghide kapasitesi buna bağlıdır)."""
    jd = parse_jpeg(data)
    return int(sum((c.coeffs.reshape(-1, 64)[:, 1:] != 0).sum() for c in jd.components))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    (OUT / "covers").mkdir(parents=True, exist_ok=True)

    # BOSSbase aileleri: train_eval.py ile AYNI eğitim/test ayrımı (karşılaştırılabilirlik için)
    d = np.load(ROOT / "datasets/features/steghide.npz")
    fams = np.unique(d["cover"])
    np.random.default_rng(2026).shuffle(fams)
    boss_test = set(fams[int(0.7 * fams.size):])
    with open(ROOT / "datasets/covers/manifest.csv", encoding="utf-8") as f:
        src = {r["file"]: r["source"] for r in csv.DictReader(f)}

    rows = []
    for i, (fam, pgm) in enumerate(sorted(src.items()), 1):
        img = cv2.imread(str(ROOT / "datasets/raw/BOSSbase_subset" / pgm), cv2.IMREAD_GRAYSCALE)
        rng = random.Random(fam)
        for kind in rng.sample(KINDS, 2):
            data, meta = variant(img, kind, rng)
            path = OUT / "covers" / f"{Path(fam).stem}_{kind}.jpg"
            path.write_bytes(data)
            rows.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"), "family": fam,
                         "kind": kind, **meta, "nonzero_ac": nonzero_ac(data),
                         "split": "test" if fam in boss_test else "train"})
        if i % 100 == 0:
            print(f"  BOSSbase {i}/{len(src)}")

    # Wikimedia: aile = sayfa kimliği (whatsapp_sim kopyası kendi orijinaliyle aynı ailede)
    rw = ROOT / "datasets/real_world"
    files = [p for g in ("camera", "web", "whatsapp_sim") for p in sorted((rw / g).glob("*.jpg"))]
    page = {p: p.stem.split("_")[1] for p in files}
    pages = sorted(set(page.values()))
    random.Random(2026).shuffle(pages)
    wm_test = set(pages[:len(pages) // 2])
    skipped = 0
    for p in files:
        data = p.read_bytes()
        try:
            nz = nonzero_ac(data)
        except NotImplementedError:
            skipped += 1          # progressive JPEG
            continue
        rows.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"), "family": "wm_" + page[p],
                     "kind": p.parent.name, "q1": "", "q2": "", "scale": "", "nonzero_ac": nz,
                     "split": "test" if page[p] in wm_test else "train"})
    print(f"  Wikimedia: {len(files) - skipped} görsel ({skipped} progressive atlandı)")

    with open(OUT / "covers.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    from collections import Counter
    c = Counter((r["kind"], r["split"]) for r in rows)
    print("Bitti. Görsel sayıları (tür: eğitim / test):")
    for k in KINDS + ["camera", "web", "whatsapp_sim"]:
        print(f"  {k:<14} {c[(k, 'train')]:>4} / {c[(k, 'test')]:<4}")


if __name__ == "__main__":
    main()
