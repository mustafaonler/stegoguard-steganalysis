"""Çalıştırma: python -m unittest discover -s tests -v"""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
from make_lsb_samples import embed  # noqa: E402
from stegoguard import stats  # noqa: E402
from stegoguard.baseline import dct_diff, pixel_diff  # noqa: E402
from stegoguard.blind import calibration, dct_tests, pixel_tests  # noqa: E402
from stegoguard.classifier import EnsembleFLD, evaluate  # noqa: E402
from stegoguard.features import (N_FEATURES, N_FEATURES_CC, calibrate,  # noqa: E402
                                 calibrated_features, f5_beta, markov_features)
from stegoguard.jpeg_parser import coeffs_to_spatial, parse_jpeg  # noqa: E402


def natural_like(h=384, w=512, seed=0) -> np.ndarray:
    """Doğal görüntü istatistiğine yakın sentetik kapak: düzgün alanlar + kenarlar + sensör gürültüsü."""
    rng = np.random.default_rng(seed)
    img = cv2.resize(rng.normal(size=(h // 24, w // 24, 3)), (w, h), interpolation=cv2.INTER_CUBIC)
    img = (img - img.min()) / np.ptp(img) * 170 + 40
    for _ in range(12):
        c = tuple(int(x) for x in rng.integers(0, [w, h]))
        cv2.circle(img, c, int(rng.integers(10, 80)), tuple(float(x) for x in rng.uniform(20, 235, 3)), -1)
    img = cv2.GaussianBlur(img, (0, 0), 1.2) + rng.normal(0, 1.5, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


class TestJpegParser(unittest.TestCase):
    def test_reconstruction_matches_opencv(self):
        img = natural_like()
        for params in ([cv2.IMWRITE_JPEG_QUALITY, 75],
                       [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_RST_INTERVAL, 5]):
            ok, buf = cv2.imencode(".jpg", img, params)
            jd = parse_jpeg(buf.tobytes())
            y = jd.components[0]
            rec = np.clip(np.round(coeffs_to_spatial(y.coeffs, y.quant)), 0, 255)[:jd.height, :jd.width]
            ref = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2YCrCb)[..., 0]
            self.assertLessEqual(np.abs(rec - ref).max(), 1)

    def test_trailing_bytes(self):
        ok, buf = cv2.imencode(".jpg", natural_like(64, 64))
        jd = parse_jpeg(buf.tobytes() + b"SECRET-PAYLOAD")
        self.assertEqual(jd.trailing_bytes, 14)


class TestPixelBlind(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cover = natural_like()

    def test_cover_is_clean(self):
        res, _ = pixel_tests(self.cover, lossy=False, out=None)
        self.assertLess(res["chi_square_interleaved"]["p"], 0.05)
        self.assertLess(abs(res["rs_mean_estimate"]), 0.05)

    def test_full_embedding_detected_by_chi_square(self):
        # Tam kapasitede RS kötü koşullanır; bu bölgenin doğru aracı ki-kare saldırısıdır
        for t in range(5):
            res, ind = pixel_tests(embed(self.cover, 1.0, True, payload_seed=t), lossy=False, out=None)
            self.assertGreater(res["chi_square_interleaved"]["p"], 0.95)
            self.assertIn("high", {i["level"] for i in ind})

    def test_sequential_partial_length(self):
        res, _ = pixel_tests(embed(self.cover, 0.3, True, payload_seed=0), lossy=False, out=None)
        self.assertAlmostEqual(res["sequential_payload_estimate_pct"], 30, delta=6)

    def test_rs_estimates_random_rate(self):
        for rate in (0.1, 0.5, 0.8):
            res, _ = pixel_tests(embed(self.cover, rate, False, payload_seed=1), lossy=False, out=None)
            self.assertAlmostEqual(res["rs_mean_estimate"], rate, delta=0.1)


class TestDctBlind(unittest.TestCase):
    def test_jsteg_like_detected(self):
        ok, buf = cv2.imencode(".jpg", natural_like(), [cv2.IMWRITE_JPEG_QUALITY, 85])
        jd = parse_jpeg(buf.tobytes())
        clean, _ = dct_tests(jd, None)
        self.assertLess(clean["chi_square"]["p"], 0.05)
        # JSteg simülasyonu: 0 ve 1 dışındaki AC katsayılarının LSB'sini rastgele bitlerle değiştir
        rng = np.random.default_rng(1)
        for c in jd.components:
            flat = c.coeffs.reshape(-1, 64)
            ac = flat[:, 1:]
            m = ~np.isin(ac, (0, 1))
            ac[m] = (ac[m] & ~1) | rng.integers(0, 2, m.sum())
        stego, ind = dct_tests(jd, None)
        self.assertGreater(stego["chi_square"]["p"], 0.95)
        self.assertLess(stego["calibration"]["pii_ratio"], 0.5)


class TestBaseline(unittest.TestCase):
    def test_pixel_lsb_signature(self):
        cover = natural_like(128, 128)
        stego = embed(cover, 0.5, False)
        r = pixel_diff(cover, stego)
        self.assertEqual(r["changes_beyond_lsb"], 0)
        self.assertEqual(r["changed_channel_values"], int((cover != stego).sum()))

    def test_dct_diff_counts_exact_changes(self):
        ok, buf = cv2.imencode(".jpg", natural_like(128, 128), [cv2.IMWRITE_JPEG_QUALITY, 85])
        a, b = parse_jpeg(buf.tobytes()), parse_jpeg(buf.tobytes())
        y = b.components[0].coeffs
        y[0, 0, 1, 2] += 1
        y[3, 5, 0, 1] -= 1
        b.components[1].coeffs[1, 1, 2, 2] += 1
        with tempfile.TemporaryDirectory() as d:
            r = dct_diff(a, b, cv2.imdecode(buf, cv2.IMREAD_COLOR), Path(d))
            self.assertTrue(all(os.path.exists(Path(d) / f) for f in r["figures"]))
        self.assertEqual(r["total_changed"], 3)
        self.assertEqual(r["components"]["Y"]["mode_change_counts_8x8"][1][2], 1)
        self.assertEqual(r["components"]["Y"]["delta_histogram"], {-1: 1, 1: 1})


class TestStats(unittest.TestCase):
    def test_chi2_sf_reference_values(self):
        self.assertAlmostEqual(stats.chi2_sf(3.841458820694124, 1), 0.05, places=6)
        self.assertAlmostEqual(stats.chi2_sf(18.307038053275146, 10), 0.05, places=6)
        for x in (0.5, 7.0, 60.0):   # df=2 için kapalı form: exp(-x/2)
            self.assertAlmostEqual(stats.chi2_sf(x, 2), np.exp(-x / 2), places=12)


class TestFeaturesAndClassifier(unittest.TestCase):
    def test_markov_features_shape_and_probabilities(self):
        ok, buf = cv2.imencode(".jpg", natural_like(128, 128)[..., 0], [cv2.IMWRITE_JPEG_QUALITY, 75])
        c = parse_jpeg(buf.tobytes()).components[0].coeffs
        f = markov_features(c)
        self.assertEqual(f.shape, (N_FEATURES,))
        rows = f.reshape(8, 9, 9).sum(axis=2)          # 8 geçiş matrisi, her satır bir olasılık dağılımı
        self.assertTrue(np.all((np.abs(rows - 1) < 1e-9) | (rows == 0)))
        noisy = c.copy()
        m = noisy != 0
        noisy[m] += np.random.default_rng(0).choice([-1, 1], m.sum())
        self.assertGreater(np.abs(markov_features(noisy) - f).sum(), 0.1)

    def test_calibrated_features(self):
        ok, buf = cv2.imencode(".jpg", natural_like(128, 128)[..., 0], [cv2.IMWRITE_JPEG_QUALITY, 75])
        y = parse_jpeg(buf.tobytes()).components[0]
        f = calibrated_features(y.coeffs, y.quant)
        self.assertEqual(f.shape, (N_FEATURES_CC,))
        self.assertTrue(np.isfinite(f).all())
        # Kalibre edilmiş katsayılar orijinale yakın ama ızgara kaydığı için birebir aynı değil
        cal = calibrate(y.coeffs, y.quant)
        self.assertEqual(cal.shape[2:], (8, 8))
        self.assertLess(abs((cal == 0).mean() - (y.coeffs == 0).mean()), 0.05)

    def test_f5_beta_tracks_embedding_rate(self):
        from simulators import f5
        ok, buf = cv2.imencode(".jpg", natural_like(256, 256)[..., 0], [cv2.IMWRITE_JPEG_QUALITY, 75])
        y = parse_jpeg(buf.tobytes()).components[0]
        nz = int((y.coeffs.reshape(-1, 64)[:, 1:] != 0).sum())
        betas = []
        for rate in (0, 0.1, 0.3):
            c = f5(y.coeffs, int(rate * nz / 8), np.random.default_rng(3)) if rate else y.coeffs
            betas.append(f5_beta(calibrated_features(c, y.quant))[5])
        self.assertLess(betas[0], betas[1])
        self.assertLess(betas[1], betas[2])

    def test_model_remembers_feature_set(self):
        rng = np.random.default_rng(1)
        X, y = rng.normal(size=(60, 12)), np.repeat([0, 1], 30)
        e = EnsembleFLD(n_learners=5, subspace=6, feature_set="cc1368", threshold=0.7, name="uzman").fit(X, y)
        with tempfile.TemporaryDirectory() as d:
            e.save(Path(d) / "m.npz")
            back = EnsembleFLD.load(Path(d) / "m.npz")
            self.assertEqual((back.feature_set, back.threshold, back.name), ("cc1368", 0.7, "uzman"))

    def test_ensemble_learns_and_roundtrips(self):
        rng = np.random.default_rng(0)
        X = np.vstack([rng.normal(0, 1, (200, 30)), rng.normal(0.4, 1, (200, 30))])
        y = np.repeat([0, 1], 200)
        e = EnsembleFLD(n_learners=21, subspace=10).fit(X, y)
        self.assertGreater(evaluate(e.votes(X), y)["accuracy"], 0.85)
        with tempfile.TemporaryDirectory() as d:
            e.save(Path(d) / "m.npz")
            self.assertTrue(np.array_equal(EnsembleFLD.load(Path(d) / "m.npz").votes(X), e.votes(X)))


class TestSimulators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ok, buf = cv2.imencode(".jpg", natural_like(256, 256)[..., 0], [cv2.IMWRITE_JPEG_QUALITY, 75])
        cls.jd = parse_jpeg(buf.tobytes())
        cls.c = cls.jd.components[0].coeffs

    def test_f5_message_roundtrip(self):
        from simulators import _ac_view, f5, f5_extract
        for nbytes in (32, 256):
            s = f5(self.c, nbytes, np.random.default_rng(9))
            rng = np.random.default_rng(9)
            ac, _ = _ac_view(self.c)
            perm, msg = rng.permutation(ac.size), rng.integers(0, 2, 8 * nbytes)
            usable = (ac != 0).sum() - 0.51 * (np.abs(ac) == 1).sum()
            k = next(k for k in range(7, 0, -1) if msg.size <= usable * k / (2 ** k - 1))
            self.assertTrue(np.array_equal(f5_extract(s, perm, k, msg.size), msg))

    def test_pm1_and_jsteg_change_only_by_one(self):
        from simulators import jsteg, plus_minus_one
        for fn in (jsteg, plus_minus_one):
            d = fn(self.c, 256, np.random.default_rng(1)) - self.c
            self.assertEqual(np.abs(d).max(), 1)
            self.assertFalse((d[..., 0, 0] != 0).any())      # DC'ye dokunulmaz

    def test_sequential_jsteg_detected(self):
        from simulators import jsteg
        usable = (~np.isin(self.c.reshape(-1, 64)[:, 1:], (0, 1))).sum()
        self.jd.components[0].coeffs = jsteg(self.c, int(usable * 0.4) // 8, np.random.default_rng(2))
        try:
            res, _ = dct_tests(self.jd, None)
        finally:
            self.jd.components[0].coeffs = self.c
        self.assertAlmostEqual(res["sequential_payload_estimate_pct"], 40, delta=10)


class TestBlindSpecialists(unittest.TestCase):
    def test_default_specialists_run_with_own_thresholds(self):
        from stegoguard.blind import MODEL_PATHS, run_blind
        ok, buf = cv2.imencode(".jpg", natural_like(256, 256), [cv2.IMWRITE_JPEG_QUALITY, 80])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.jpg"
            p.write_bytes(buf.tobytes())
            r = run_blind(str(p), d)
            models = r["ml"]["models"]
            self.assertEqual(len(models), len(MODEL_PATHS))
            for m, path in zip(models, MODEL_PATHS):
                self.assertEqual(m["threshold"], EnsembleFLD.load(path).threshold)
                self.assertIn(m["level"], ("high", "low", "clean"))
            self.assertNotIn("ml", run_blind(str(p), d, []))          # [] → ML kapalı

    def test_verdict_names_suspected_method(self):
        from stegoguard.blind import _indicator, _verdict
        v = _verdict([_indicator("ML: F5 uzmanı", "ml", "high", "%90 oy", ""),
                      _indicator("DCT kayan ki-kare", "dct", "high", 40, "")], "jpeg")
        self.assertEqual(v["level"], "YÜKSEK ŞÜPHE")
        self.assertEqual(v["suspects"], ["F5 (matris gömme)", "JSteg tipi sıralı LSB değiştirme"])


class TestWebApi(unittest.TestCase):
    def test_blind_endpoint_reports_and_isolates_bad_files(self):
        import base64
        from stegoguard import web
        ok, buf = cv2.imencode(".jpg", natural_like(128, 128), [cv2.IMWRITE_JPEG_QUALITY, 80])
        with tempfile.TemporaryDirectory() as d:
            web.RESULTS = Path(d)                                    # grafikler geçici klasöre
            res = web.analyze_blind({"files": [
                {"name": "iyi.jpg", "data": base64.b64encode(buf.tobytes()).decode()},
                {"name": "../bozuk.jpg", "data": base64.b64encode(b"degil").decode()}]})["results"]
            self.assertEqual(res[0]["report"]["file"]["path"], "iyi.jpg")
            self.assertTrue(all(u.startswith("/results/") and u.endswith(".png") for u in res[0]["figures"]))
            self.assertEqual(res[1]["name"], "bozuk.jpg")              # yol bilgisi atılır
            self.assertIn("error", res[1])


if __name__ == "__main__":
    unittest.main()
