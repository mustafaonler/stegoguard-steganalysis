"""Adım 7 – Gerçek dünya testi: TEMİZ fotoğraflarda yanlış alarm oranı.

Gruplar (hepsi kesinlikle temiz):
  camera       Wikimedia orijinalleri (kameradan / telefondan çıktığı haliyle)
  web          Wikimedia'nın 1280 px'e küçültüp yeniden sıkıştırdığı kopyalar
  whatsapp_sim camera grubundan: 1600 px'e küçült + kalite 80 (WhatsApp'ın yaptığına YAKLAŞIK taklit)
  boss_double  BOSSbase test görselleri: önce kalite 90, sonra 75 (çift sıkıştırma deneyi)
  boss_single  aynı görseller tek sıkıştırma, kalite 75 (karşılaştırma için)

  python lab/real_world_test.py
  → datasets/real_world/whatsapp_sim/*.jpg, datasets/features/real_world_clean.npz
"""
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from stegoguard.classifier import EnsembleFLD  # noqa: E402
from stegoguard.features import markov_features  # noqa: E402
from stegoguard.jpeg_parser import parse_jpeg  # noqa: E402

RW = ROOT / "datasets/real_world"
MODELS = {"steghide": ROOT / "models/steghide_ensemble.npz",
          "evrensel": ROOT / "models/universal_ensemble.npz"}


def make_whatsapp_sim():
    out = RW / "whatsapp_sim"
    out.mkdir(exist_ok=True)
    for f in sorted((RW / "camera").glob("*.jpg")):
        dest = out / f.name.replace(".jpg", "_wa.jpg")
        if dest.exists():
            continue
        img = cv2.imdecode(np.fromfile(str(f), np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            continue
        s = 1600 / max(img.shape[:2])
        if s < 1:
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        buf.tofile(str(dest))


def boss_test_jpegs() -> dict:
    """train_eval.py ile aynı test aileleri; tek ve çift sıkıştırılmış halleri bellekte üretilir."""
    d = np.load(ROOT / "datasets/features/steghide.npz")
    fams = np.unique(d["cover"])
    rng = np.random.default_rng(2026)
    rng.shuffle(fams)
    with open(ROOT / "datasets/covers/manifest.csv", encoding="utf-8") as f:
        src = {r["file"]: r["source"] for r in csv.DictReader(f)}
    out = {"boss_single": [], "boss_double": []}
    for fam in fams[int(0.7 * fams.size):]:
        img = cv2.imread(str(ROOT / "datasets/raw/BOSSbase_subset" / src[fam]), cv2.IMREAD_GRAYSCALE)
        out["boss_single"].append((fam, cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()))
        q90 = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1], cv2.IMREAD_GRAYSCALE)
        out["boss_double"].append((fam, cv2.imencode(".jpg", q90, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()))
    return out


def features_of(data: bytes):
    try:
        jd = parse_jpeg(data)
    except NotImplementedError as e:          # progressive JPEG vb.
        return None, str(e)
    return markov_features(jd.components[0].coeffs), f"{jd.width}x{jd.height}"


def features_of_file(path: str):
    return features_of(Path(path).read_bytes())


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    make_whatsapp_sim()
    groups = {g: [(str(p.relative_to(ROOT)), None) for p in sorted((RW / g).glob("*.jpg"))]
              for g in ("camera", "web", "whatsapp_sim")}
    groups.update({g: [(name, data) for name, data in v] for g, v in boss_test_jpegs().items()})

    t0 = time.time()
    rows = []   # (grup, ad, özellikler | None, not)
    with ProcessPoolExecutor() as ex:
        for g, items in groups.items():
            files = [n for n, d in items if d is None]
            blobs = [d for n, d in items if d is not None]
            res = list(ex.map(features_of_file, [str(ROOT / f) for f in files], chunksize=2)) + \
                list(ex.map(features_of, blobs, chunksize=8))
            names = files + [n for n, d in items if d is not None]
            rows += [(g, n, f, note) for n, (f, note) in zip(names, res)]
            print(f"  {g:<13} {len(items):>3} görsel işlendi ({time.time() - t0:.0f} sn)")

    models = {k: EnsembleFLD.load(p) for k, p in MODELS.items()}
    ok = [r for r in rows if r[2] is not None]
    X = np.array([r[2] for r in ok])
    votes = {k: m.votes(X) for k, m in models.items()}

    print("\nTEMİZ görsellerde YANLIŞ ALARM oranı (düşük = iyi)")
    print(f" {'grup':<14}{'görsel':>7}{'desteklenmeyen':>16}" + "".join(f"{k + ' modeli':>18}" for k in models))
    for g in groups:
        idx = [i for i, r in enumerate(ok) if r[0] == g]
        unsup = sum(1 for r in rows if r[0] == g and r[2] is None)
        cells = "".join(f"{'%' + format(100 * (votes[k][idx] > 0.5).mean(), '.0f'):>18}" if idx else f"{'-':>18}"
                        for k in models)
        print(f" {g:<14}{len(idx):>7}{unsup:>16}{cells}")

    print("\nAlarm verilen dosyalar (steghide modeli):")
    for i, r in enumerate(ok):
        if votes["steghide"][i] > 0.5 and not r[0].startswith("boss"):
            print(f"   {r[1]:<52} {r[3]:<11} oy %{100 * votes['steghide'][i]:.0f}")
    unsup = [r for r in rows if r[2] is None]
    if unsup:
        print(f"\nDesteklenmeyen {len(unsup)} dosya: {unsup[0][3]} (ör. {unsup[0][1]})")

    np.savez_compressed(ROOT / "datasets/features/real_world_clean.npz",
                        X=X, group=np.array([r[0] for r in ok]), name=np.array([r[1] for r in ok]))
    print(f"\nÖzellikler kaydedildi → datasets/features/real_world_clean.npz ({time.time() - t0:.0f} sn)")


if __name__ == "__main__":
    main()
