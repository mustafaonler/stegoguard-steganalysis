"""Adım 6 – Gerçek dünya temiz görselleri: Wikimedia Commons'tan rastgele fotoğraflar.

Wikimedia Commons, Wikipedia'nın serbest lisanslı görsel arşividir. Resmî API ile rastgele
dosyalar seçilir ve yalnızca gerçek kamera/telefon fotoğrafları alınır (EXIF'te kamera
modeli bulunan JPEG'ler; diyagram, logo, tarama vb. elenir).

İki kategori:
  camera/  → orijinal dosya, kameradan çıktığı (ya da yükleyenin kaydettiği) haliyle
  web/     → Wikimedia'nın 1280 px'e küçültüp YENİDEN sıkıştırdığı kopya ("internet görseli")

  python lab/fetch_wikimedia.py --dry-run     # yalnızca seçim + kesin boyut
  python lab/fetch_wikimedia.py               # indir
Çıktı: datasets/real_world/{camera,web}/*.jpg + manifest.csv (başlık, lisans, yazar, kaynak)
"""
import argparse
import csv
import json
import sys
import time
import urllib.parse
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = "https://commons.wikimedia.org/w/api.php"
# Wikimedia, istemcinin kendini tanıtmasını ister (anonim/genel User-Agent'lar engellenebilir)
UA = "StegoGuard/0.1 (student image-steganalysis research project; Python urllib)"


def http_get(url: str, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if attempt == retries - 1:
                raise
            # 429 = "çok fazla istek": sunucunun söylediği kadar (Retry-After) bekle
            wait = int(e.headers.get("Retry-After", 0) or 0) if e.code == 429 else 0
            wait = max(wait, 30 * (attempt + 1)) if e.code == 429 else 5 * (attempt + 1)
            print(f"  HTTP {e.code}, {wait} sn bekleniyor...", flush=True)
            time.sleep(wait)
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
            print(f"  tekrar deneniyor ({e})", flush=True)


def random_photos(min_width: int):
    """Rastgele Commons dosyalarından gerçek fotoğraf olanları üretir (sonsuz akış)."""
    params = {"action": "query", "format": "json", "generator": "random", "grnnamespace": 6,
              "grnlimit": 20, "prop": "imageinfo", "iiurlwidth": 1280,
              "iiprop": "url|size|mime|commonmetadata|extmetadata",
              "iiextmetadatafilter": "LicenseShortName|Artist"}
    while True:
        t0 = time.time()
        # Aynı adres tekrar istenirse sunucu önbellekteki (aynı) "rastgele" yanıtı döndürür;
        # her isteğe benzersiz bir requestid ekleyerek önbelleği atlatıyoruz.
        params["requestid"] = f"{time.time_ns()}"
        raw = http_get(API + "?" + urllib.parse.urlencode(params))
        data = json.loads(raw)
        for page in data.get("query", {}).get("pages", {}).values():
            ii = (page.get("imageinfo") or [{}])[0]
            if ii.get("mime") != "image/jpeg" or ii.get("width", 0) < min_width:
                continue
            meta = {m["name"]: m["value"] for m in ii.get("commonmetadata", [])}
            if not isinstance(meta.get("Model"), str):          # kamera modeli yok → fotoğraf değil
                continue
            ext = ii.get("extmetadata", {})
            yield {"pageid": page["pageid"], "title": page["title"], "url": ii["url"],
                   "thumburl": ii.get("thumburl", ""), "size": ii["size"],
                   "width": ii["width"], "height": ii["height"], "camera": meta["Model"],
                   "license": ext.get("LicenseShortName", {}).get("value", ""),
                   "artist": ext.get("Artist", {}).get("value", "")[:120],
                   "page": "https://commons.wikimedia.org/?curid=" + str(page["pageid"])}
        time.sleep(1)   # API'ye nazik davran


def select(a) -> tuple[list, list]:
    """Rastgele akıştan istenen sayıda orijinal ve web kopyası seçer."""
    camera, web, seen = [], [], set()
    for f in a.exclude:                 # daha önce seçilmiş fotoğrafları tekrar seçme
        sel = json.loads(Path(f).read_text(encoding="utf-8"))
        seen |= {p["pageid"] for p in sel["camera"] + sel["web"]}
    for p in random_photos(min_width=1600):
        if p["pageid"] in seen:
            continue
        seen.add(p["pageid"])
        if len(camera) < a.camera and p["size"] <= a.max_mb * 1e6:
            camera.append(p)
        elif len(web) < a.web and p["thumburl"]:
            web.append(p)
        if len(seen) % 10 == 0:
            print(f"  aday: {len(seen)}  orijinal {len(camera)}/{a.camera}  web {len(web)}/{a.web}", flush=True)
        if len(camera) >= a.camera and len(web) >= a.web:
            break
    return camera, web


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=40, help="orijinal fotoğraf sayısı")
    ap.add_argument("--web", type=int, default=60, help="küçültülmüş web kopyası sayısı")
    ap.add_argument("--max-mb", type=float, default=6.0, help="orijinal başına üst sınır (MB)")
    ap.add_argument("--out", default=str(ROOT / "datasets/real_world"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--exclude", nargs="*", default=[], help="hariç tutulacak selection.json dosyaları")
    a = ap.parse_args()

    out = Path(a.out)
    sel_file = out / "selection.json"
    if not a.dry_run and sel_file.exists():
        # --dry-run'da boyutu ölçülen seçimin AYNISINI indir
        sel = json.loads(sel_file.read_text(encoding="utf-8"))
        camera, web = sel["camera"], sel["web"]
        print(f"Kayıtlı seçim kullanılıyor: {sel_file}")
    else:
        camera, web = select(a)
    cam_mb = sum(p["size"] for p in camera) / 1e6
    print(f"Seçildi: {len(camera)} orijinal ({cam_mb:.1f} MB, kesin) + {len(web)} web kopyası "
          f"(~{len(web) * 0.35:.0f} MB, tahmini) – {len({p['camera'] for p in camera + web})} farklı kamera modeli")
    if a.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        sel_file.write_text(json.dumps({"camera": camera, "web": web}, ensure_ascii=False, indent=1),
                            encoding="utf-8")
        print(f"Seçim kaydedildi → {sel_file}")
        return

    # Önce küçük web kopyaları (Wikimedia'nın önerdiği thumbnail'lar), sonra büyük orijinaller.
    # Orijinaller için sunucu programlı indirmeyi sınırlıyor (HTTP 429) → aralarında uzun bekleme.
    jobs = [(p, p["thumburl"], out / "web" / f"wm_{p['pageid']}_w1280.jpg", 2) for p in web] + \
           [(p, p["url"], out / "camera" / f"wm_{p['pageid']}.jpg", 20) for p in camera]
    for d in ("camera", "web"):
        (out / d).mkdir(parents=True, exist_ok=True)

    def fetch(job):
        p, url, dest, pause = job
        if not dest.exists():     # kaldığı yerden devam: inmiş dosyaları atla
            data = http_get(url)
            if data[:2] != b"\xff\xd8":
                raise ValueError(f"JPEG değil: {url}")
            dest.write_bytes(data)
            time.sleep(pause)     # Wikimedia'nın hız sınırına uy: tek bağlantı, dosyalar arası bekleme
        return dest.stat().st_size

    total, t0 = 0, time.time()
    for i, n in enumerate(map(fetch, jobs), 1):
        total += n
        if i % 10 == 0 or i == len(jobs):
            print(f"  {i}/{len(jobs)}  {total / 1e6:.1f} MB  ({time.time() - t0:.0f} sn)", flush=True)
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["file", "category", "title", "camera", "width", "height",
                                          "license", "artist", "page", "source_url"])
        w.writeheader()
        for p, url, dest, _ in jobs:
            w.writerow({"file": f"{dest.parent.name}/{dest.name}", "category": dest.parent.name,
                        "title": p["title"], "camera": p["camera"], "width": p["width"],
                        "height": p["height"], "license": p["license"], "artist": p["artist"],
                        "page": p["page"], "source_url": url})
    print(f"Bitti → {out}  (lisans/kaynak bilgisi: manifest.csv)")


if __name__ == "__main__":
    main()
