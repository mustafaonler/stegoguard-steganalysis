"""Adım 0 – BOSSbase'den yalnızca ihtiyaç duyulan görselleri indirir (1,67 GB yerine ~%5'i).

ZIP formatında dosyaların "içindekiler" listesi (central directory) arşivin SONUNDADIR ve
her dosyanın arşiv içindeki bayt konumunu söyler. Sunucu HTTP Range isteklerini
desteklediği için:
  1) yalnızca arşivin son kısmını indirip listeyi okuruz,
  2) seçtiğimiz N görselin bayt aralıklarını paralel bağlantılarla çekeriz,
  3) her birini açıp CRC32 ile bütünlüğünü doğrularız.

  python lab/fetch_bossbase_subset.py --n 500            # indir
  python lab/fetch_bossbase_subset.py --n 500 --dry-run  # sadece boyut tahmini
"""
import argparse
import random
import struct
import sys
import time
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

URL = "https://dde.binghamton.edu/download/ImageDB/BOSSbase_1.01.zip"
ROOT = Path(__file__).resolve().parents[1]


def get_range(start: int, end: int, retries: int = 6) -> bytes:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                if r.status != 206:
                    raise IOError(f"Sunucu kısmi içerik döndürmedi (HTTP {r.status})")
                return r.read()
        except Exception as e:
            if attempt == retries - 1:
                raise
            time.sleep(3 * (attempt + 1))
            print(f"  tekrar deneniyor ({e})")


def total_size() -> int:
    req = urllib.request.Request(URL, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers["Content-Range"].split("/")[1])


def read_central_directory(size: int) -> list[dict]:
    tail = get_range(size - 65536, size - 1)
    i = tail.rfind(b"PK\x05\x06")                         # End Of Central Directory
    if i < 0:
        raise ValueError("ZIP sonu bulunamadı")
    n_entries, cd_size, cd_offset = struct.unpack("<HII", tail[i + 10:i + 20])
    print(f"Arşivde {n_entries} kayıt; içindekiler listesi {cd_size / 1024:.0f} KB indiriliyor...")
    cd = get_range(cd_offset, cd_offset + cd_size - 1)
    entries, p = [], 0
    for _ in range(n_entries):
        if cd[p:p + 4] != b"PK\x01\x02":
            raise ValueError("Bozuk içindekiler listesi")
        method, = struct.unpack("<H", cd[p + 10:p + 12])
        crc, csize, usize = struct.unpack("<III", cd[p + 16:p + 28])
        nlen, elen, clen = struct.unpack("<HHH", cd[p + 28:p + 34])
        offset, = struct.unpack("<I", cd[p + 42:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8", "replace")
        entries.append({"name": name, "method": method, "crc": crc, "csize": csize,
                        "usize": usize, "offset": offset, "extra": elen})
        p += 46 + nlen + elen + clen
    return entries


def fetch_member(e: dict) -> bytes:
    # Yerel başlık (30 bayt + ad + ekstra) + sıkıştırılmış veri; ekstra alan uzunluğu
    # yerel başlıkta farklı olabileceği için küçük bir pay bırakıyoruz.
    raw = get_range(e["offset"], e["offset"] + 30 + 1024 + e["extra"] + e["csize"])
    if raw[:4] != b"PK\x03\x04":
        raise ValueError(f"{e['name']}: yerel başlık bulunamadı")
    nlen, elen = struct.unpack("<HH", raw[26:30])
    comp = raw[30 + nlen + elen:30 + nlen + elen + e["csize"]]
    if e["method"] == 0:
        data = comp
    elif e["method"] == 8:
        data = zlib.decompress(comp, -15)
    else:
        raise ValueError(f"{e['name']}: desteklenmeyen sıkıştırma yöntemi {e['method']}")
    if zlib.crc32(data) & 0xFFFFFFFF != e["crc"]:
        raise ValueError(f"{e['name']}: CRC32 uyuşmuyor (bozuk indirme)")
    return data


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "datasets/raw/BOSSbase_subset"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    entries = [e for e in read_central_directory(total_size()) if e["name"].lower().endswith(".pgm")]
    chosen = random.Random(a.seed).sample(sorted(entries, key=lambda e: e["name"]), a.n)
    total = sum(e["csize"] for e in chosen)
    print(f"{len(entries)} görselden {a.n} tanesi seçildi → indirilecek: {total / 1e6:.1f} MB")
    if a.dry_run:
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [e for e in chosen if not (out / Path(e["name"]).name).exists()]   # kaldığı yerden devam
    print(f"Zaten inmiş: {a.n - len(todo)}, kalan: {len(todo)}  ({a.workers} paralel bağlantı)")
    t0, done, nbytes = time.time(), 0, 0
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch_member, e): e for e in todo}
        for f in as_completed(futs):
            e = futs[f]
            data = f.result()
            (out / Path(e["name"]).name).write_bytes(data)   # yalnızca dosya adı: yol enjeksiyonu yok
            done += 1
            nbytes += e["csize"]
            if done % 25 == 0 or done == len(todo):
                dt = time.time() - t0
                print(f"  {done}/{len(todo)}  {nbytes / 1e6:.1f} MB  {nbytes / dt / 1024:.0f} KB/s")
    print(f"Bitti → {out}")


if __name__ == "__main__":
    main()
