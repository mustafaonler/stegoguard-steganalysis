"""Adım 13 – Yüksek kaliteli temiz görseller (kalite 88–98).

Gerçek kamera fotoğraflarının çoğu kalite 95–100 ile kaydedilir; çeşitlendirilmiş veri setinde
ise son sıkıştırma kalitesi 70–95 aralığındaydı. Model bu yüzden kamera orijinallerinde daha
fazla yanlış alarm veriyordu. Bu betik her BOSSbase görselinden bir "high_quality" varyantı
ekler: yarısı tek sıkıştırma, yarısı çift sıkıştırma (son kalite 88–98).

Mevcut satırlara dokunmaz; covers.csv'ye yeni satırlar ekler ve yalnızca yeni görseller için
steghide iş listesi yazar:
  python lab/add_hq_covers.py
  → datasets/diverse/covers/*_high_quality.jpg, datasets/diverse/steghide_jobs_hq.csv
"""
import csv
import random
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "lab")]
from prepare_diverse_covers import jpeg, nonzero_ac  # noqa: E402

OUT = ROOT / "datasets/diverse"
RATES = {"r005": 0.05, "r010": 0.10, "r020": 0.20}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = list(csv.DictReader(open(OUT / "covers.csv", encoding="utf-8")))
    if any(r["kind"] == "high_quality" for r in rows):
        print("high_quality varyantları zaten eklenmiş.")
        return
    split = {r["family"]: r["split"] for r in rows}
    with open(ROOT / "datasets/covers/manifest.csv", encoding="utf-8") as f:
        src = {r["file"]: r["source"] for r in csv.DictReader(f)}

    new = []
    for i, (fam, pgm) in enumerate(sorted(src.items()), 1):
        img = cv2.imread(str(ROOT / "datasets/raw/BOSSbase_subset" / pgm), cv2.IMREAD_GRAYSCALE)
        rng = random.Random(fam + "|hq")
        q2 = rng.randint(88, 98)
        if rng.random() < 0.5:
            data, q1 = jpeg(img, q2).tobytes(), ""
        else:
            q1 = rng.choice([q for q in range(70, 99) if q != q2])
            data = jpeg(cv2.imdecode(jpeg(img, q1), cv2.IMREAD_GRAYSCALE), q2).tobytes()
        path = OUT / "covers" / f"{Path(fam).stem}_high_quality.jpg"
        path.write_bytes(data)
        new.append({"path": str(path.relative_to(ROOT)).replace("\\", "/"), "family": fam,
                    "kind": "high_quality", "q1": q1, "q2": q2, "scale": "",
                    "nonzero_ac": nonzero_ac(data), "split": split[fam]})
        if i % 100 == 0:
            print(f"  {i}/{len(src)}")

    with open(OUT / "covers.csv", "a", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=list(rows[0])).writerows(new)
    with open(OUT / "steghide_jobs_hq.csv", "w", newline="\n", encoding="utf-8") as f:
        for r in new:
            stem = Path(r["path"]).stem
            for tag, rate in RATES.items():
                nb = max(16, int(rate * r["nonzero_ac"] / 8))
                f.write(f'{r["path"]},datasets/diverse/stego/steghide/{tag}/{stem}_steghide_{tag}.jpg,{nb}\n')
    print(f"{len(new)} yüksek kaliteli görsel eklendi; {3 * len(new)} steghide işi → steghide_jobs_hq.csv")


if __name__ == "__main__":
    main()
