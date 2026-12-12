"""Modül 2 – Kör Steganaliz (Blind Steganalysis): referans görüntü olmadan analiz.

"Şifreli veri rastgeledir, dolayısıyla LSB'lerde kusursuz %50 dağılım yaratır" sezgisi
doğrudur ama tek başına ayırt edici değildir: doğal görüntülerin LSB düzlemi de zaten
~%50'dir. Ayırt edici olan, gömmenin *değer çiftleri* ve *komşuluk* istatistiklerinde
bıraktığı izdir. Bu modül şu testleri uygular:

Piksel uzayı (PNG/BMP gibi kayıpsız formatlar için anlamlı):
  • LSB oranı + komşu LSB uyumu            – sezgisel %50 kontrolü (bilgi amaçlı)
  • Ki-kare saldırısı (Westfeld)             – çift frekanslarının eşitlenmesi
  • Kayan ki-kare eğrisi                     – sıralı gömülen bölgenin uzunluğu
  • RS analizi (Fridrich)                    – gömme oranı tahmini
  • Görsel saldırı (LSB düzlemi görüntüsü)

DCT uzayı (JPEG – steghide, JSteg, OutGuess, F5 vb. burada çalışır):
  • DCT ki-kare + kayan eğri                 – JSteg tipi LSB değiştirme
  • Çift dengesizlik indeksi (PII)          – katsayı LSB'lerinin "%50'ye çekilmesi"
  • Kalibrasyon (Fridrich)                   – 4 piksel kırpıp yeniden kuantize ederek
                                               kapak (cover) istatistiğini tahmin etme
Makine öğrenmesi (JPEG) – iki uzman model, her biri kendi eşiğiyle:
  • steghide/±1 uzmanı (Markov 648 + FLD)    – histogramı koruyan steghide ve ±1 gömme
  • F5 uzmanı (kalibre özellik + F5 β)       – matris gömmeli F5
Yapısal:
  • EOI/IEND sonrası eklenmiş veri, meta veri segmentleri
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import io_utils, stats, viz
from .classifier import EnsembleFLD
from .features import FEATURE_SETS
from .jpeg_parser import JpegData, coeffs_to_spatial, parse_jpeg, spatial_to_coeffs

# Eşikler (literatürdeki tipik değerler; kendi temiz görüntü korpusunuzla ayarlayın)
CHI_P_HIGH = 0.95        # p > 0.95: çiftler şüpheli derecede eşit
RS_LOW, RS_HIGH = 0.04, 0.10
PII_RATIO_HIGH = 0.5     # gözlenen PII, kalibre edilmiş PII'nin yarısından azsa
SLIDING_MIN_PCT = 3.0    # kayan eğride en az %3'lük "çiftler eşit" bölgesi
SEQ_MEAN_P, SEQ_LAST_P = 0.5, 0.3   # sıralı bölge kuralı (JSteg simülasyonuyla ayarlandı:
                                    # %99 tespit, 150 temiz görselde 0 yanlış alarm)
ML_LOW_MARGIN = 0.10         # model oyu: > eşik → enfekte, eşiğin 10 puan altına kadar → sınırda

# Varsayılan modeller: çeşitlendirilmiş temiz görsellerle (tek/çift sıkıştırma, küçültme, yüksek
# kalite, kamera, web, WhatsApp benzeri) eğitilmiş iki uzman. Eşikleri model dosyasında saklıdır
# (5 katlı çapraz doğrulamayla birlikte seçildi: ortalama yanlış alarm ≤ %5, hiçbir türde > %15).
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
MODEL_PATHS = [MODELS_DIR / "steghide_pm1_specialist.npz", MODELS_DIR / "f5_specialist.npz"]
TRAIN_QUALITY_RANGE = (70, 98)   # eğitim görsellerinin JPEG kalite aralığı (+ yüksek kalite kopyalar)
_models: dict = {}           # birden çok dosya analiz edilirken model bir kez yüklenir


def _indicator(test, domain, level, value, detail):
    return {"test": test, "domain": domain, "level": level, "value": value, "detail": detail}


# --------------------------------------------------------------------------- piksel
def pixel_tests(img: np.ndarray, lossy: bool, out: Path | None) -> tuple[dict, list]:
    res: dict = {"per_channel": {}}
    ind: list = []
    chans = io_utils.channels(img)
    for name, ch in chans:
        bits = ch & 1
        rs = stats.rs_analysis(ch)
        res["per_channel"][name] = {
            "lsb_ones_ratio": float(bits.mean()),
            "lsb_neighbor_agreement": float((bits[:, 1:] == bits[:, :-1]).mean()),
            "pair_imbalance_index": stats.pair_imbalance_index(ch),
            "chi_square": stats.chi_square_attack(ch),
            "rs": rs,
        }
    # Çoğu LSB aracı kanalları serpiştirilmiş (B,G,R,B,G,R,...) sırayla doldurur
    stream = img.reshape(-1)
    res["chi_square_interleaved"] = stats.chi_square_attack(stream)
    xs, ps = stats.chi_square_sliding(stream)
    res["chi_square_sliding"] = {"percent": xs, "p": ps}
    res["sequential_payload_estimate_pct"] = _leading_high(xs, ps)
    rs_est = [c["rs"]["p_estimate"] for n, c in res["per_channel"].items() if n != "A"]
    res["rs_mean_estimate"] = float(np.mean(rs_est))

    sev = "info" if lossy else None
    note = " (JPEG'de piksel LSB'si gömme taşımaz – bilgi amaçlı)" if lossy else ""
    p_full = res["chi_square_interleaved"]["p"]
    if p_full is not None:
        ind.append(_indicator("Piksel ki-kare (tüm görüntü)", "pixel",
                              sev or ("high" if p_full > CHI_P_HIGH else "clean"), round(p_full, 4),
                              "p>0.95 ise (2k,2k+1) çiftleri eşitlenmiş demektir → tam kapasite LSB gömme" + note))
    seq = res["sequential_payload_estimate_pct"]
    ind.append(_indicator("Piksel kayan ki-kare", "pixel",
                          sev or ("high" if seq >= SLIDING_MIN_PCT else "clean"), seq,
                          f"Görüntünün ilk ~%{seq:.0f}'lik kısmında çiftler eşit (sıralı gömme bölgesi)" + note))
    rsm = res["rs_mean_estimate"]
    ind.append(_indicator("RS analizi", "pixel",
                          sev or ("high" if rsm > RS_HIGH else "low" if rsm > RS_LOW else "clean"),
                          round(rsm, 4), f"Tahmini gömme oranı ≈ %{100 * rsm:.1f} (bit/piksel/kanal)" + note))
    ratios = [c["lsb_ones_ratio"] for c in res["per_channel"].values()]
    ind.append(_indicator("LSB 1-oranı (%50 sezgisi)", "pixel", "info",
                          [round(r, 4) for r in ratios],
                          "Doğal görüntüler de ~0.5 verir; tek başına kanıt değildir"))

    if out is not None:
        res["figures"] = [
            io_utils.save_image(out / "lsb_plane.png", viz.upscale(viz.lsb_plane(img))),
            io_utils.save_image(out / "chi_square_pixel.png", viz.line_plot(
                {"p (piksel, serpistirilmis BGR)": (xs, ps)},
                "Kayan ki-kare saldirisi - piksel uzayi", "taranan veri (%)", "p-degeri",
                hline=CHI_P_HIGH)),
        ]
    return res, ind


def _leading_high(xs, ps, thr=SEQ_LAST_P, mean_thr=SEQ_MEAN_P) -> float:
    """Sıralı gömme uzunluğu tahmini: p-değerlerinin ORTALAMASI ≥ 0.5 olan ve p > 0.3
    noktasında biten en uzun başlangıç bölgesi.

    Neden p≈1 aranmıyor? Çiftler gerçekten eşitse ("H0 doğru") p-değeri 0 ile 1 arasında
    RASTGELE dağılır. Temiz bölgede ise veri arttıkça p hızla 0'a iner. Ayırt edici olan
    "p'nin sıfırdan belirgin uzak kalması"dır. Ayrıca ilk noktalar az veriyle hesaplanır
    (JPEG'de %1 ≈ birkaç yüz katsayı); bu yüzden bölgenin ortalamasına bakılır."""
    last, total = 0.0, 0.0
    for i, (x, p) in enumerate(zip(xs, ps), 1):
        p = p if p == p else 0.0          # NaN → 0
        total += p
        if total / i >= mean_thr and p > thr:
            last = x
    return last


# --------------------------------------------------------------------------- DCT
def _ac_values(jd: JpegData) -> np.ndarray:
    return np.concatenate([c.coeffs.reshape(-1, 64)[:, 1:].ravel() for c in jd.components])


def _blockiness(plane: np.ndarray) -> float:
    h, w = (plane.shape[0] // 8) * 8, (plane.shape[1] // 8) * 8
    p = plane[:h, :w]
    rows = np.abs(p[7:h - 1:8, :] - p[8::8, :]).sum()
    cols = np.abs(p[:, 7:w - 1:8] - p[:, 8::8]).sum()
    n = p[7:h - 1:8, :].size + p[:, 7:w - 1:8].size
    return float((rows + cols) / n) if n else 0.0


def _features(c: np.ndarray) -> dict:
    ac = c.reshape(-1, 64)[:, 1:].ravel()
    n = ac.size
    glob = np.array([(ac == k).sum() for k in range(-8, 9)]) / n
    modes = {}
    for (u, v) in [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]:
        m = c[..., u, v].ravel()
        modes[f"{u}{v}"] = np.array([(m == k).sum() for k in range(-5, 6)]) / m.size
    return {"global_hist": glob, "modes": modes, "zeros": float((ac == 0).mean()),
            "pii": stats.pair_imbalance_index(ac, exclude=(0, 1))}


def calibration(jd: JpegData) -> dict:
    """Fridrich kalibrasyonu (yalnız luminans).

    Çözülmüş görüntü 4x4 piksel kırpılır ve aynı kuantizasyon tablosuyla yeniden DCT'lenir.
    Kırpma 8x8 ızgarayı kaydırdığı için gömmenin izi kaybolur ve elde edilen histogram,
    *orijinal kapağın* histogramının iyi bir tahminidir. Gözlenen ile kalibre edilen
    arasındaki fark ne kadar büyükse, katsayılar o kadar manipüle edilmiştir.
    """
    y = jd.components[0]
    plane = np.clip(np.round(coeffs_to_spatial(y.coeffs, y.quant)), 0, 255)
    plane = plane[:jd.height, :jd.width]
    cal = spatial_to_coeffs(plane[4:, 4:], y.quant)
    cal_plane = np.clip(np.round(coeffs_to_spatial(cal, y.quant)), 0, 255)
    fo, fc = _features(y.coeffs), _features(cal)
    mode_l1 = {k: float(np.abs(fo["modes"][k] - fc["modes"][k]).sum()) for k in fo["modes"]}
    return {
        "global_hist_l1": float(np.abs(fo["global_hist"] - fc["global_hist"]).sum()),
        "mode_hist_l1": mode_l1,
        "mode_hist_l1_mean": float(np.mean(list(mode_l1.values()))),
        "zeros_observed": fo["zeros"], "zeros_calibrated": fc["zeros"],
        "pii_observed": fo["pii"], "pii_calibrated": fc["pii"],
        "blockiness_observed": _blockiness(plane), "blockiness_calibrated": _blockiness(cal_plane),
        "hist_observed_-8..8": fo["global_hist"], "hist_calibrated_-8..8": fc["global_hist"],
    }


def dct_tests(jd: JpegData, out: Path | None) -> tuple[dict, list]:
    ind: list = []
    ac = _ac_values(jd)
    res = {
        "components": {c.name: {"blocks": list(c.coeffs.shape[:2]), "sampling": f"{c.h}x{c.v}"}
                       for c in jd.components},
        "ac_coefficients": int(ac.size),
        "nonzero_ac": int((ac != 0).sum()),
        "usable_for_jsteg": int((~np.isin(ac, (0, 1))).sum()),
        "estimated_quality": estimate_quality(jd.components[0].quant),
    }
    nz = ac[ac != 0]
    res["odd_ratio_nonzero"] = float((np.abs(nz) & 1).mean()) if nz.size else None
    res["chi_square"] = stats.chi_square_attack(ac, exclude=(0, 1))
    xs, ps = stats.chi_square_sliding(ac, exclude=(0, 1))
    res["chi_square_sliding"] = {"percent": xs, "p": ps}
    res["sequential_payload_estimate_pct"] = _leading_high(xs, ps)
    try:
        res["calibration"] = calibration(jd)
    except Exception as e:   # çok küçük görüntülerde kırpma sonrası blok kalmayabilir
        res["calibration"] = {"error": str(e)}

    p = res["chi_square"]["p"]
    if p is not None:
        ind.append(_indicator("DCT ki-kare (JSteg tipi)", "dct",
                              "high" if p > CHI_P_HIGH else "clean", round(p, 4),
                              "p>0.95 ise katsayı çiftleri eşitlenmiş demektir (LSB değiştirme)"))
    seq = res["sequential_payload_estimate_pct"]
    ind.append(_indicator("DCT kayan ki-kare", "dct",
                          "high" if seq >= SLIDING_MIN_PCT else "clean", seq,
                          f"Katsayıların ilk ~%{seq:.0f}'inde çiftler eşit"))
    cal = res["calibration"]
    if "error" not in cal and cal["pii_observed"] is not None and cal["pii_calibrated"]:
        ratio = cal["pii_observed"] / cal["pii_calibrated"]
        cal["pii_ratio"] = ratio
        ind.append(_indicator("Çift dengesizlik indeksi (gözlenen/kalibre)", "dct",
                              "high" if ratio < PII_RATIO_HIGH else "clean", round(ratio, 3),
                              "<0.5 ise katsayı LSB'leri rastgeleleştirilmiş (%50'ye çekilmiş) demektir"))
    if "error" not in cal:
        ind.append(_indicator("Kalibrasyon mod-histogram L1", "dct", "info",
                              round(cal["mode_hist_l1_mean"], 4),
                              "Mutlak eşik yok: temiz görüntü korpusuyla karşılaştırın "
                              "(steghide histogramı koruduğu için bu metrik daha hassastır)"))
        ind.append(_indicator("Bloklanma (gözlenen vs kalibre)", "dct", "info",
                              [round(cal["blockiness_observed"], 3), round(cal["blockiness_calibrated"], 3)],
                              "Gömme blok sınırlarındaki süreksizliği artırma eğilimindedir"))

    if out is not None:
        res["figures"] = [io_utils.save_image(out / "chi_square_dct.png", viz.line_plot(
            {"p (AC katsayilari, 0/1 haric)": (xs, ps)},
            "Kayan ki-kare saldirisi - DCT uzayi", "taranan katsayi (%)", "p-degeri",
            hline=CHI_P_HIGH))]
        if "error" not in cal:
            ks = list(range(-8, 9))
            res["figures"].append(io_utils.save_image(out / "dct_histogram_calibration.png", viz.line_plot(
                {"gozlenen": (ks, list(cal["hist_observed_-8..8"])),
                 "kalibre (kapak tahmini)": (ks, list(cal["hist_calibrated_-8..8"]))},
                "Y AC katsayi histogrami: gozlenen vs kalibre", "katsayi degeri", "oran",
                ylim=(0.0, float(max(cal["hist_observed_-8..8"].max(), cal["hist_calibrated_-8..8"].max())) * 1.05))))
    return res, ind


def estimate_quality(q: np.ndarray) -> int | None:
    """Luminans tablosunu IJG/libjpeg standart tablosuyla eşleştirerek kalite tahmini."""
    std = np.array([16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55,
                    14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62,
                    18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92,
                    49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99]).reshape(8, 8)
    best, err = None, None
    for qual in range(1, 101):
        s = 5000 / qual if qual < 50 else 200 - 2 * qual
        t = np.clip((std * s + 50) // 100, 1, 255)
        e = np.abs(t - q).sum()
        if err is None or e < err:
            best, err = qual, e
    return best if err is not None and err <= 64 else None


# --------------------------------------------------------------------------- ML
def ml_tests(jd: JpegData, model_paths: list | None) -> tuple[dict, list]:
    """Her uzman modelin kararı: 101 FLD hakeminin kaçı 'enfekte' diyor, bu oran eşiği aşıyor mu?"""
    paths = [Path(m) for m in (model_paths or [])]
    missing = [str(m) for m in paths if not m.exists()]
    if not paths or missing:
        return {"error": "Model bulunamadı: " + (", ".join(missing) or "-") +
                         " – önce: python lab/train_specialists.py"}, []
    y = jd.components[0]
    feats: dict = {}                     # aynı özellik seti birden çok modelde bir kez hesaplanır
    quality = estimate_quality(y.quant)
    lo, hi = TRAIN_QUALITY_RANGE
    mismatch = [f"JPEG kalitesi {quality} (eğitim aralığı: {lo}–{hi})"] \
        if quality is not None and not lo - 5 <= quality <= hi else []
    results, ind = [], []
    for path in paths:
        key = str(path)
        if key not in _models:
            _models[key] = EnsembleFLD.load(path)
        model = _models[key]
        if model.feature_set not in feats:
            feats[model.feature_set] = FEATURE_SETS[model.feature_set](y.coeffs, y.quant)
        vote = float(model.votes(feats[model.feature_set])[0])
        t = model.threshold
        level = "high" if vote > t else "low" if vote > t - ML_LOW_MARGIN else "clean"
        results.append({"name": model.name, "path": key, "vote": vote, "threshold": t, "level": level})
        detail = (f"'Enfekte' oy oranı %{100 * vote:.0f} (101 hakem; eşik %{100 * t:.0f}, "
                  f"%{100 * (t - ML_LOW_MARGIN):.0f}–{100 * t:.0f} sınırda). Model: {path.name}")
        if level == "high":
            detail += f". Olası yöntem: {_suspect(model.name)}"
        if mismatch:
            detail += ". Uyarı – kaynak uyuşmazlığı: " + "; ".join(mismatch)
        ind.append(_indicator(f"ML: {model.name}", "ml", level, f"%{100 * vote:.0f} oy", detail))
    return {"models": results, "estimated_quality": quality, "source_mismatch": mismatch}, ind


def _suspect(model_name: str) -> str:
    """Model adından şüpheli gömme ailesi (rapor için)."""
    n = model_name.lower()
    if "f5" in n:
        return "F5 (matris gömme)"
    if "steghide" in n:
        return "steghide / ±1 tipi gömme"
    return "eğitimdeki gömme yöntemlerinden biri"


# --------------------------------------------------------------------------- yapısal
def structural_tests(fmt: str, data: bytes, jd: JpegData | None) -> tuple[dict, list]:
    ind: list = []
    res: dict = {}
    if fmt == "jpeg" and jd is not None:
        res["segments"] = [{"name": s.name, "offset": s.offset, "length": s.length, "info": s.info}
                           for s in jd.segments]
        res["trailing_bytes"] = jd.trailing_bytes
        com = [s for s in jd.segments if s.name == "COM"]
        if com:
            ind.append(_indicator("COM segmenti", "structure", "low", len(com),
                                  "Yorum segmenti veri taşıyabilir: " + "; ".join(s.info for s in com)))
        trailing = jd.trailing_bytes
    elif fmt == "png":
        trailing = io_utils.png_trailing_bytes(data)
        res["trailing_bytes"] = trailing
    else:
        trailing = 0
    if trailing and trailing > 0:
        ind.append(_indicator("Dosya sonu sonrası veri", "structure", "high", trailing,
                              f"Görüntü bittikten sonra {trailing} bayt eklenmiş (append tekniği)"))
    return res, ind


# --------------------------------------------------------------------------- ana akış
def run_blind(path: str, out_dir: str, model_paths: list | None = None) -> dict:
    """model_paths: None → varsayılan uzmanlar; [] → ML kullanma."""
    if model_paths is None:
        model_paths = MODEL_PATHS
    out = Path(out_dir)
    data = io_utils.read_bytes(path)
    info = io_utils.file_info(path, data)
    fmt = info["format"]
    img = io_utils.load_pixels(data)
    report = {"module": "blind", "file": info, "shape": list(img.shape)}
    indicators: list = []

    jd = None
    if fmt == "jpeg":
        try:
            jd = parse_jpeg(data)
        except NotImplementedError as e:
            report["dct"] = {"error": str(e)}
    report["pixel"], ind = pixel_tests(img, lossy=(fmt == "jpeg"), out=out)
    indicators += ind
    if jd is not None:
        report["dct"], ind = dct_tests(jd, out)
        indicators += ind
        if model_paths:
            report["ml"], ind = ml_tests(jd, model_paths)
            indicators += ind
    report["structure"], ind = structural_tests(fmt, data, jd)
    indicators += ind

    report["indicators"] = indicators
    report["verdict"] = _verdict(indicators, fmt)
    io_utils.save_json(out / "blind_report.json", report)
    return report


def _verdict(indicators: list, fmt: str) -> dict:
    high = [i["test"] for i in indicators if i["level"] == "high"]
    low = [i["test"] for i in indicators if i["level"] == "low"]
    suspects = [_suspect(i["test"]) for i in indicators if i["domain"] == "ml" and i["level"] == "high"]
    if any(i["level"] == "high" and "kayan ki-kare" in i["test"].lower() and i["domain"] == "dct"
           for i in indicators):
        suspects.append("JSteg tipi sıralı LSB değiştirme")
    if high:
        level, text = "YÜKSEK ŞÜPHE", "Gizli veri izine dair güçlü istatistiksel kanıt var."
        if suspects:
            text += " Olası yöntem: " + ", ".join(suspects) + "."
    elif low:
        level, text = "ŞÜPHELİ", "Zayıf göstergeler var; ek inceleme önerilir."
    else:
        level, text = "BELİRGİN İZ YOK", "Uygulanan testler anomali bulmadı."
    caveat = None
    if fmt == "jpeg" and not high:
        caveat = ("Not: 'İz yok' sonucu 'kesin temiz' anlamına gelmez. Histogram testleri "
                  "steghide'a karşı zayıftır; ML uzmanları da çok düşük yük oranlarını "
                  "(≈0.05 bit/katsayı) ve eğitimde görmediği gömme araçlarını kaçırabilir.")
    return {"level": level, "summary": text, "high": high, "low": low, "suspects": suspects,
            "caveat": caveat}


_LEVEL_TAG = {"high": "[!!]", "low": "[! ]", "clean": "[ok]", "info": "[ i]"}


def print_blind(r: dict) -> None:
    f = r["file"]
    print("=" * 72)
    print(f" StegoGuard · Kör Analiz : {f['path']}")
    print("=" * 72)
    print(f" Format: {f['format'].upper()}  Boyut: {f['size_bytes']} B  Matris: {r['shape']}")
    print(f" SHA-256: {f['sha256']}")
    if "dct" in r and "error" not in r["dct"]:
        d = r["dct"]
        print(f" JPEG: bileşenler {d['components']}  tahmini kalite: {d['estimated_quality']}")
        print(f"       AC katsayı: {d['ac_coefficients']:,}  sıfır-dışı: {d['nonzero_ac']:,}  "
              f"(0/1 dışı: {d['usable_for_jsteg']:,})")
    elif "dct" in r:
        print(f" DCT analizi yapılamadı: {r['dct']['error']}")
    print()
    for i in r["indicators"]:
        print(f" {_LEVEL_TAG[i['level']]} {i['test']:<44} {str(i['value']):<22}")
        print(f"       {i['detail']}")
    v = r["verdict"]
    print("\n" + "-" * 72)
    print(f" SONUÇ: {v['level']} – {v['summary']}")
    if v["caveat"]:
        print(f" {v['caveat']}")
