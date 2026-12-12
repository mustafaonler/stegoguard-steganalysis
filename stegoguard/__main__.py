"""StegoGuard komut satırı arayüzü.

Örnekler:
  python -m stegoguard baseline "images(sifresiz).jpeg" images.jpeg
  python -m stegoguard blind images.jpeg "images(sifresiz).jpeg"
  python -m stegoguard web            # tarayıcı arayüzü: http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .baseline import print_baseline, run_baseline
from .blind import MODEL_PATHS, print_blind, run_blind


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="stegoguard", description="LSB / DCT steganaliz aracı")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("baseline", help="Temiz ve şüpheli görüntüyü karşılaştır")
    b.add_argument("clean")
    b.add_argument("suspect")
    b.add_argument("-o", "--out", default="reports/baseline")

    k = sub.add_parser("blind", help="Referanssız kör analiz (birden çok dosya verilebilir)")
    k.add_argument("files", nargs="+")
    k.add_argument("-o", "--out", default="reports/blind")
    k.add_argument("--model", nargs="+", default=[str(m) for m in MODEL_PATHS],
                   help="eğitilmiş model dosyaları (.npz); varsayılan: steghide/±1 ve F5 uzmanları")
    k.add_argument("--no-model", action="store_true", help="ML modelini kullanma")

    w = sub.add_parser("web", help="Tarayıcı arayüzünü başlat (yalnızca bu bilgisayardan erişilir)")
    w.add_argument("--port", type=int, default=8000)
    w.add_argument("--no-browser", action="store_true", help="tarayıcıyı otomatik açma")

    a = ap.parse_args(argv)
    if a.cmd == "web":
        from .web import serve
        serve(a.port, open_browser=not a.no_browser)
    elif a.cmd == "baseline":
        r = run_baseline(a.clean, a.suspect, a.out)
        print_baseline(r)
        print(f"\n Rapor ve görseller: {Path(a.out).resolve()}")
    else:
        rows = []
        for f in a.files:
            out = Path(a.out) / Path(f).stem
            try:
                r = run_blind(f, str(out), [] if a.no_model else [Path(m) for m in a.model])
            except (OSError, ValueError) as e:   # bulunamayan / bozuk dosya: diğerlerine devam
                print(f" [HATA] {f}: {e}\n")
                continue
            print_blind(r)
            print(f" Rapor ve görseller: {out.resolve()}\n")
            rows.append(r)
        if len(rows) > 1:
            _comparison_table(rows)
    return 0


def _comparison_table(rows: list) -> None:
    """Kör metrikleri yan yana: mutlak eşiği olmayan kalibrasyon metrikleri için faydalı."""
    print("=" * 72)
    print(" Karşılaştırma tablosu (her dosya bağımsız, kör analiz edildi)")
    print("=" * 72)
    hdr = (f" {'dosya':<24}{'sonuç':<17}{'ML oyları':>12}{'DCT χ² p':>10}{'PII o/k':>9}"
           f"{'mod L1':>9}{'RS':>8}")
    print(hdr)
    print(" (ML oyları: model sırasıyla, varsayılan = steghide/±1 uzmanı / F5 uzmanı)")
    for r in rows:
        d = r.get("dct", {})
        cal = d.get("calibration", {}) if "error" not in d else {}
        chi = d.get("chi_square", {}).get("p")
        votes = [m["vote"] for m in r.get("ml", {}).get("models", [])]
        vote_txt = "/".join(f"%{100 * v:.0f}" for v in votes) or "-"
        print(f" {Path(r['file']['path']).name[:23]:<24}{r['verdict']['level']:<17}{vote_txt:>12}"
              f"{_fmt(chi):>10}{_fmt(cal.get('pii_ratio')):>9}{_fmt(cal.get('mode_hist_l1_mean')):>9}"
              f"{_fmt(r['pixel']['rs_mean_estimate']):>8}")


def _fmt(v) -> str:
    return "-" if v is None else f"{v:.4f}"


if __name__ == "__main__":
    sys.exit(main())
