"""Modül 1 – Referanslı Karşılaştırma (Baseline Analysis).

İki katmanda fark çıkarır:
  1) Piksel uzayı : çözülmüş piksel matrisleri çıkarılır (NumPy), LSB düzlemleri XOR'lanır.
  2) DCT uzayı    : (iki dosya da JPEG ise) kuantize DCT katsayıları bit-tam karşılaştırılır.

steghide JPEG'e gömerken piksel LSB'lerine değil DCT katsayılarına dokunur. Bir katsayıdaki
±1'lik değişim ters DCT ile bloğun 64 pikselinin tamamına yayılır; bu yüzden piksel farkı
"LSB ile sınırlı" görünmez. Gerçek gömme izi DCT uzayındadır.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import io_utils, viz
from .jpeg_parser import JpegData, parse_jpeg


def pixel_diff(clean: np.ndarray, suspect: np.ndarray, out: Path | None = None) -> dict:
    if clean.shape != suspect.shape:
        return {"error": f"Boyutlar farklı: {clean.shape} vs {suspect.shape}"}
    a = clean.astype(np.int16)
    b = suspect.astype(np.int16)
    d = b - a
    a3 = a[..., None] if a.ndim == 2 else a
    d3 = d[..., None] if d.ndim == 2 else d
    xor = (clean ^ suspect)
    xor3 = xor[..., None] if xor.ndim == 2 else xor

    changed_vals = d3 != 0
    changed_px = changed_vals.any(axis=2)
    lsb_flipped = (xor3 & 1) != 0
    lsb_only = xor3 == 1                 # yalnızca bit-0 farklı
    higher_bits = (xor3 & 0xFE) != 0     # LSB dışındaki bitler de değişmiş
    absd = np.abs(d3[changed_vals])
    mags, cnts = np.unique(absd, return_counts=True) if absd.size else ([], [])

    names = [n for n, _ in io_utils.channels(clean)]
    res = {
        "shape": list(clean.shape),
        "total_pixels": int(changed_px.size),
        "changed_pixels": int(changed_px.sum()),
        "changed_pixel_ratio": float(changed_px.mean()),
        "total_channel_values": int(a3.size),
        "changed_channel_values": int(changed_vals.sum()),
        "lsb_flipped_values": int(lsb_flipped.sum()),
        "lsb_only_changes": int(lsb_only.sum()),
        "changes_beyond_lsb": int(higher_bits.sum()),
        "max_abs_diff": int(absd.max()) if absd.size else 0,
        "abs_diff_histogram": {int(m): int(c) for m, c in zip(mags, cnts)},
        "per_channel": {n: {"changed": int(changed_vals[..., i].sum()),
                            "lsb_flipped": int(lsb_flipped[..., i].sum())}
                        for i, n in enumerate(names)},
    }
    n = res["changed_channel_values"]
    if n == 0:
        res["interpretation"] = "Piksel matrisleri birebir aynı."
    elif res["changes_beyond_lsb"] / n < 0.01:
        res["interpretation"] = ("Değişikliklerin ~tamamı yalnızca LSB'de: uzamsal LSB "
                                 "steganografisinin klasik imzası.")
    else:
        res["interpretation"] = (
            f"Değişen değerlerin %{100 * res['changes_beyond_lsb'] / n:.1f}'i LSB'nin ötesinde "
            f"(maks |fark| = {res['max_abs_diff']}). Bu uzamsal LSB değil; dönüşüm (DCT) uzayında "
            "gömme veya yeniden sıkıştırma izidir. DCT analizine bakın.")

    if out is not None:
        files = []
        mag = np.abs(d3).max(axis=2)
        files.append(io_utils.save_image(out / "pixel_diff_heatmap.png",
                                         viz.upscale(viz.heatmap(mag))))
        files.append(io_utils.save_image(out / "pixel_changed_overlay.png",
                                         viz.upscale(viz.overlay(clean, changed_px))))
        files.append(io_utils.save_image(out / "lsb_flip_mask.png",
                                         viz.upscale((lsb_flipped.any(axis=2) * 255).astype(np.uint8))))
        files.append(io_utils.save_image(out / "lsb_plane_clean.png", viz.upscale(viz.lsb_plane(clean))))
        files.append(io_utils.save_image(out / "lsb_plane_suspect.png", viz.upscale(viz.lsb_plane(suspect))))
        res["figures"] = files
    return res


def dct_diff(ja: JpegData, jb: JpegData, base_img: np.ndarray | None = None,
             out: Path | None = None) -> dict:
    res: dict = {}
    if (ja.width, ja.height) != (jb.width, jb.height) or len(ja.components) != len(jb.components):
        return {"error": "JPEG boyutları/bileşen sayıları farklı – katsayı karşılaştırması yapılamaz"}
    qt_same = all(np.array_equal(ca.quant, cb.quant) for ca, cb in zip(ja.components, jb.components))
    res["quant_tables_identical"] = qt_same
    if not qt_same:
        res["warning"] = ("Kuantizasyon tabloları farklı: dosya yeniden sıkıştırılmış. Katsayı "
                          "farkları gömmeden değil yeniden kodlamadan kaynaklanıyor olabilir.")
    total_changed = 0
    total_coeffs = 0
    comps = {}
    files = []
    for ca, cb in zip(ja.components, jb.components):
        A, B = ca.coeffs, cb.coeffs
        diff = B - A
        ch = diff != 0
        deltas, dcnt = np.unique(diff[ch], return_counts=True) if ch.any() else ([], [])
        mode_counts = ch.sum(axis=(0, 1))
        block_counts = ch.sum(axis=(2, 3))
        ha = _hist(A)
        hb = _hist(B)
        keys = sorted(set(ha) | set(hb))
        hist_l1 = sum(abs(ha.get(k, 0) - hb.get(k, 0)) for k in keys)
        info = {
            "blocks": [int(A.shape[0]), int(A.shape[1])],
            "coefficients": int(A.size),
            "changed": int(ch.sum()),
            "changed_ratio": float(ch.mean()),
            "changed_dc": int(ch[..., 0, 0].sum()),
            "blocks_with_changes": int((block_counts > 0).sum()),
            "delta_histogram": {int(k): int(v) for k, v in zip(deltas, dcnt)},
            "changes_involving_zero": int((ch & ((A == 0) | (B == 0))).sum()),
            "parity_flips": int((ch & (((A ^ B) & 1) == 1)).sum()),
            "histogram_l1_change": int(hist_l1),
            "value_histogram_clean": {k: ha[k] for k in sorted(ha) if -6 <= k <= 6},
            "value_histogram_suspect": {k: hb[k] for k in sorted(hb) if -6 <= k <= 6},
            "mode_change_counts_8x8": mode_counts.astype(int),
        }
        comps[ca.name] = info
        total_changed += info["changed"]
        total_coeffs += info["coefficients"]
        if out is not None:
            files.append(io_utils.save_image(
                out / f"dct_modes_{ca.name}.png",
                viz.grid_8x8(mode_counts, f"{ca.name}: degisen katsayi sayisi (u,v)")))
            if base_img is not None:
                files.append(io_utils.save_image(
                    out / f"dct_blocks_{ca.name}.png",
                    viz.upscale(viz.blend_heatmap(base_img, _fit(block_counts, base_img, ja, ca)))))
    res["components"] = comps
    res["total_coefficients"] = total_coeffs
    res["total_changed"] = total_changed
    res["changed_ratio"] = total_changed / total_coeffs if total_coeffs else 0.0
    if total_changed:
        # Toplam üzerinden: az değişiklikli renk bileşenleri oranı tek başına bozmamalı
        hist_l1_total = sum(c["histogram_l1_change"] for c in comps.values())
        res["histogram_l1_ratio"] = hist_l1_total / total_changed
        hist_kept = res["histogram_l1_ratio"] <= 0.1
        res["interpretation"] = (
            f"{total_changed} DCT katsayısı (%{100 * res['changed_ratio']:.3f}) değişmiş, "
            f"{sum(c['blocks_with_changes'] for c in comps.values())} blokta. "
            f"Histogram L1 farkı / değişen katsayı = %{100 * res['histogram_l1_ratio']:.1f}. "
            + ("Global katsayı histogramı neredeyse aynı kalmış: değer takası ile birinci dereceden "
               "istatistikleri koruyan gömme (steghide'ın graf-teorik yöntemi). Bu nedenle "
               "histogram tabanlı kör testler (ki-kare) bu dosyada zayıf kalır."
               if hist_kept else
               "Global histogram belirgin biçimde değişmiş: histogram tabanlı kör testler "
               "(ki-kare / PII) bu tür gömmeyi yakalayabilir."))
    else:
        res["interpretation"] = "DCT katsayıları birebir aynı (fark yalnızca meta veri/Huffman kodlamasında)."
    if out is not None:
        res["figures"] = files
    return res


def _hist(c: np.ndarray) -> dict:
    v, n = np.unique(c.reshape(-1, 64)[:, 1:], return_counts=True)
    return {int(a): int(b) for a, b in zip(v, n)}


def _fit(block_counts: np.ndarray, base_img: np.ndarray, jd: JpegData, comp) -> np.ndarray:
    """Alt-örneklenmiş bileşenin blok haritasını görüntü koordinatlarına taşır."""
    hmax = max(c.h for c in jd.components)
    vmax = max(c.v for c in jd.components)
    sy, sx = 8 * vmax // comp.v, 8 * hmax // comp.h
    big = np.kron(block_counts, np.ones((sy, sx), block_counts.dtype))
    h, w = base_img.shape[:2]
    return big[:h, :w]


def _segments_diff(ja: JpegData, jb: JpegData) -> dict:
    sa = [f"{s.name}({s.info})" if s.info and not s.name == "SOS" else s.name for s in ja.segments]
    sb = [f"{s.name}({s.info})" if s.info and not s.name == "SOS" else s.name for s in jb.segments]
    return {"clean": sa, "suspect": sb, "identical": sa == sb,
            "trailing_bytes": {"clean": ja.trailing_bytes, "suspect": jb.trailing_bytes}}


def run_baseline(clean_path: str, suspect_path: str, out_dir: str) -> dict:
    out = Path(out_dir)
    da, db = io_utils.read_bytes(clean_path), io_utils.read_bytes(suspect_path)
    report = {"module": "baseline",
              "clean": io_utils.file_info(clean_path, da),
              "suspect": io_utils.file_info(suspect_path, db)}
    report["hash_identical"] = report["clean"]["sha256"] == report["suspect"]["sha256"]
    report["size_delta_bytes"] = len(db) - len(da)
    clean = io_utils.load_pixels(da)
    suspect = io_utils.load_pixels(db)
    report["pixel"] = pixel_diff(clean, suspect, out)

    if report["clean"]["format"] == report["suspect"]["format"] == "jpeg":
        try:
            ja, jb = parse_jpeg(da), parse_jpeg(db)
            report["jpeg_structure"] = _segments_diff(ja, jb)
            report["dct"] = dct_diff(ja, jb, clean, out)
        except NotImplementedError as e:
            report["dct"] = {"error": str(e)}
    io_utils.save_json(out / "baseline_report.json", report)
    return report


def print_baseline(r: dict) -> None:
    c, s = r["clean"], r["suspect"]
    print("=" * 72)
    print(" StegoGuard · Referanslı Karşılaştırma")
    print("=" * 72)
    print(f" Temiz   : {c['path']}  ({c['size_bytes']} B)  md5={c['md5']}")
    print(f" Şüpheli : {s['path']}  ({s['size_bytes']} B)  md5={s['md5']}")
    print(f" Hash aynı mı: {'EVET' if r['hash_identical'] else 'HAYIR'}   "
          f"Boyut farkı: {r['size_delta_bytes']:+d} B")
    p = r["pixel"]
    print("\n[Piksel uzayı]")
    if "error" in p:
        print("  ", p["error"])
    else:
        print(f"  Değişen piksel        : {p['changed_pixels']:,} / {p['total_pixels']:,} "
              f"(%{100 * p['changed_pixel_ratio']:.2f})")
        print(f"  Değişen kanal değeri  : {p['changed_channel_values']:,}")
        print(f"  LSB'si çevrilen       : {p['lsb_flipped_values']:,}  "
              f"(yalnız LSB değişen: {p['lsb_only_changes']:,})")
        print(f"  LSB ötesi değişim     : {p['changes_beyond_lsb']:,}   maks |fark| = {p['max_abs_diff']}")
        print(f"  |fark| dağılımı       : {dict(list(p['abs_diff_histogram'].items())[:8])}")
        print(f"  → {p['interpretation']}")
    if "jpeg_structure" in r:
        js = r["jpeg_structure"]
        print("\n[JPEG yapısı]")
        print(f"  Temiz   : {' '.join(js['clean'])}")
        print(f"  Şüpheli : {' '.join(js['suspect'])}")
        print(f"  EOI sonrası bayt: {js['trailing_bytes']}")
    if "dct" in r:
        d = r["dct"]
        print("\n[DCT katsayı uzayı]")
        if "error" in d:
            print("  ", d["error"])
        else:
            if d.get("warning"):
                print("  !", d["warning"])
            for name, ci in d["components"].items():
                print(f"  {name:>2}: {ci['changed']:>6} / {ci['coefficients']:<8} katsayı değişti "
                      f"| blok: {ci['blocks_with_changes']} | DC: {ci['changed_dc']} "
                      f"| Δ: {ci['delta_histogram']} | histogram L1 farkı: {ci['histogram_l1_change']}")
            print(f"  → {d['interpretation']}")
