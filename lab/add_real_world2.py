"""Adım 15 – İkinci gerçek fotoğraf setini (datasets/real_world2) veri setine ekler.

Uzman modeller gerçek fotoğraflarda fazla yanlış alarm veriyordu, çünkü eğitimde yalnızca
21 kamera ve 29 web fotoğrafı vardı. Bu betik yeni fotoğrafları ekler:
  • camera/       orijinaller
  • web/          Wikimedia'nın 1280 px kopyaları
  • whatsapp_sim/ orijinallerden türetilen WhatsApp benzeri kopyalar (1600 px, kalite 80)
Aileler (sayfa kimliği) %70 eğitim / %30 test olarak ayrılır; whatsapp kopyası orijinaliyle
aynı ailededir. covers.csv'ye satır ekler ve steghide iş listesi yazar.

  python lab/add_real_world2.py
  → datasets/diverse/steghide_jobs_rw2.csv
"""
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lab")]
from prepare_diverse_covers import nonzero_ac  # noqa: E402

RW = ROOT / "datasets/real_world2"
OUT = ROOT / "datasets/diverse"
RATES = {"r005": 0.05, "r010": 0.10, "r020": 0.20}


def make_whatsapp_sim():
    (RW / "whatsapp_sim").mkdir(exist_ok=True)
    for f in sorted((RW / "camera").glob("*.jpg")):
        dest = RW / "whatsapp_sim" / f.name.replace(".jpg", "_wa.jpg")
        if dest.exists():
            continue
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        s = 1600 / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(str(dest))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = list(csv.DictReader(open(OUT / "covers.csv", encoding="utf-8")))
    if any(r["path"].startswith("datasets/real_world2/") for r in rows):
        print("real_world2 zaten eklenmiş.")
        return
    make_whatsapp_sim()
    files = [p for g in ("camera", "web", "whatsapp_sim") for p in sorted((RW / g).glob("*.jpg"))]
    pages = sorted({p.stem.split("_")[1] for p in files})
    random.Random(2027).shuffle(pages)
    test_pages = set(pages[:int(0.3 * len(pages))])

    new, skipped = [], 0
    for p in files:
        data = p.read_bytes()
        try:
            nz = nonzero_ac(data)
        except (NotImplementedError, ValueError):     # progressive / bozuk JPEG
            skipped += 1
            continue
        page = p.stem.split("_")[1]
        new.append({"path": str(p.relative_to(ROOT)).replace("\\", "/"), "family": "wm_" + page,
                    "kind": p.parent.name, "q1": "", "q2": "", "scale": "", "nonzero_ac": nz,
                    "split": "test" if page in test_pages else "train"})
    with open(OUT / "covers.csv", "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=list(rows[0])).writerows(new)
    with open(OUT / "steghide_jobs_rw2.csv", "w", newline="\n", encoding="utf-8") as f:
        for r in new:
            stem = Path(r["path"]).stem
            for tag, rate in RATES.items():
                nb = max(16, int(rate * r["nonzero_ac"] / 8))
                f.write(f'{r["path"]},datasets/diverse/stego/steghide/{tag}/{stem}_steghide_{tag}.jpg,{nb}\n')
    from collections import Counter
    c = Counter((r["kind"], r["split"]) for r in new)
    print(f"{len(new)} görsel eklendi ({skipped} desteklenmeyen atlandı); {3 * len(new)} steghide işi.")
    for k in ("camera", "web", "whatsapp_sim"):
        print(f"  {k:<13} eğitim {c[(k, 'train')]:>3} / test {c[(k, 'test')]:>3}")


if __name__ == "__main__":
    main()
