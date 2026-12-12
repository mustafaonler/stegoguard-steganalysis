"""Modül 3a – Özellik çıkarma: JPEG'den sabit uzunlukta "parmak izi" vektörü.

Markov geçiş olasılıkları (Shi, Chen & Chen, 2006; Chen & Shi, 2008)
--------------------------------------------------------------------
Doğal bir fotoğrafta komşu DCT katsayıları birbirine benzer. Bu benzerliği
"bir farktan sonra hangi fark gelir?" olasılıklarıyla ölçeriz:

  1) F = |katsayılar|  (mutlak değer)
  2) Komşu farkları:   Fh(u,v) = F(u,v) - F(u,v+1)    (yatay, benzer şekilde dikey/çaprazlar)
  3) Farkları [-T, T] aralığına kırp (T = 4 → 9 olası değer)
  4) Geçiş matrisi:    M(i,j) = P( sonraki fark = j | şimdiki fark = i )   → 9 x 9 = 81 sayı

steghide'ın rastgele ±1 değişimleri bu olasılıkları hafifçe "bulanıklaştırır": örneğin
0 → 0 geçişinin olasılığı azalır, 0 → ±1 geçişleri artar. Tek bir görselde fark çok
küçüktür; model bu küçük kaymayı yüzlerce örnekten öğrenir.

İki ölçekte hesaplanır (her biri 4 yön x 81 = 324 özellik, toplam 648):
  • Blok içi    : aynı 8x8 bloktaki komşu frekanslar
  • Bloklar arası: komşu bloklardaki AYNI frekans (u,v)
Dosya boyutu, meta veri vb. hiçbir bilgi kullanılmaz: yalnızca katsayı ilişkileri.

Kartezyen kalibrasyon (Kodovský & Fridrich, 2009) – "cc" özellik seti
--------------------------------------------------------------------
Görsel çözülür, 4x4 piksel kırpılır ve aynı kuantizasyon tablosuyla yeniden DCT'lenir.
Kırpma 8x8 ızgarayı kaydırdığı için gömmenin izi kaybolur; elde edilen katsayılar
"bu görselin temiz hali nasıl olurdu?" sorusunun tahminidir. Model hem gözlenen hem de
kalibre edilmiş özellikleri birlikte görür ve aradaki farkı öğrenir. Böylece görselin
içeriği ve sıkıştırma geçmişi (ör. çift sıkıştırma) büyük ölçüde etkisizleşir.
Ayrıca histogram özellikleri eklenir: F5 katsayıları sıfıra düşürdüğü için (büzülme)
0 ve ±1 değerlerinin oranı değişir; Markov geçişleri bunu tek başına iyi yakalayamaz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .jpeg_parser import coeffs_to_spatial, parse_jpeg, spatial_to_coeffs

T = 4                       # fark eşiği
K = 2 * T + 1               # 9 olası fark değeri
DIRECTIONS = ("yatay", "dikey", "çapraz", "ters-çapraz")
N_FEATURES = 2 * len(DIRECTIONS) * K * K   # 648


def _transition(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a'daki değer i iken b'deki komşunun j olma olasılığı: (K, K) matris."""
    a = np.clip(a, -T, T) + T
    b = np.clip(b, -T, T) + T
    m = np.bincount((a * K + b).ravel(), minlength=K * K).reshape(K, K).astype(np.float64)
    rows = m.sum(axis=1, keepdims=True)
    rows[rows == 0] = 1
    return m / rows


def markov_2d(F: np.ndarray) -> np.ndarray:
    """2B dizi için 4 yönlü Markov özellikleri (4 x 81 = 324)."""
    F = np.abs(F).astype(np.int32)
    fh = F[:, :-1] - F[:, 1:]          # yatay fark
    fv = F[:-1, :] - F[1:, :]          # dikey fark
    fd = F[:-1, :-1] - F[1:, 1:]       # çapraz fark (sol üst → sağ alt)
    fm = F[:-1, 1:] - F[1:, :-1]       # ters-çapraz fark (sağ üst → sol alt)
    mats = [
        _transition(fh[:, :-1], fh[:, 1:]),
        _transition(fv[:-1, :], fv[1:, :]),
        _transition(fd[:-1, :-1], fd[1:, 1:]),
        _transition(fm[:-1, 1:], fm[1:, :-1]),
    ]
    return np.concatenate([m.ravel() for m in mats])


def markov_features(coeffs: np.ndarray) -> np.ndarray:
    """coeffs: (blok_y, blok_x, 8, 8) kuantize DCT katsayıları → 648 özellik."""
    bh, bw = coeffs.shape[:2]
    # Blok içi düzen: bloklar görüntüdeki yerlerinde, her blok kendi 8x8 frekansıyla
    intra = coeffs.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)
    # Bloklar arası düzen: önce frekans, sonra blok → komşu hücreler = komşu bloklarda aynı frekans
    inter = coeffs.transpose(2, 0, 3, 1).reshape(8 * bh, 8 * bw)
    return np.concatenate([markov_2d(intra), markov_2d(inter)])


def feature_names() -> list[str]:
    names = []
    for scale in ("blokici", "bloklararasi"):
        for d in DIRECTIONS:
            for i in range(-T, T + 1):
                for j in range(-T, T + 1):
                    names.append(f"{scale}_{d}_{i:+d}->{j:+d}")
    return names


def extract_file(path: str | Path) -> np.ndarray:
    """Bir JPEG dosyasının özellik vektörü (yalnızca luminans / Y bileşeni)."""
    jd = parse_jpeg(Path(path).read_bytes())
    return markov_features(jd.components[0].coeffs)


# --------------------------------------------------------------------------- "cc" özellik seti
HIST_MODES = [(0, 1), (1, 0), (1, 1), (0, 2), (2, 0)]   # düşük frekanslı AC modları


def histogram_features(coeffs: np.ndarray) -> np.ndarray:
    """Global AC histogramı (-5..5) + 5 düşük frekans modunun histogramı (-2..2) = 36."""
    ac = coeffs.reshape(-1, 64)[:, 1:].ravel()
    glob = np.array([(ac == k).sum() for k in range(-5, 6)]) / max(ac.size, 1)
    modes = []
    for u, v in HIST_MODES:
        m = coeffs[..., u, v].ravel()
        modes.append(np.array([(m == k).sum() for k in range(-2, 3)]) / max(m.size, 1))
    return np.concatenate([glob, *modes])


def calibrate(coeffs: np.ndarray, quant: np.ndarray) -> np.ndarray:
    """Kapak (cover) tahmini: çöz → 4x4 piksel kırp → aynı tabloyla yeniden kuantize et."""
    plane = np.clip(np.round(coeffs_to_spatial(coeffs, quant)), 0, 255)
    return spatial_to_coeffs(plane[4:, 4:], quant)


def calibrated_features(coeffs: np.ndarray, quant: np.ndarray) -> np.ndarray:
    """[Markov(gözlenen), Markov(kalibre), histogram(gözlenen), histogram(kalibre)] = 1368."""
    cal = calibrate(coeffs, quant)
    return np.concatenate([markov_features(coeffs), markov_features(cal),
                           histogram_features(coeffs), histogram_features(cal)])


N_FEATURES_CC = 2 * N_FEATURES + 2 * (11 + 5 * len(HIST_MODES))   # 1368


def f5_beta(cc: np.ndarray) -> np.ndarray:
    """F5'e özel: değiştirilen katsayı oranının (β) tahmini – Fridrich, Goljan & Hogea (2002).

    F5 katsayıların mutlak değerini azaltır; bu yüzden 0'ların sayısı artar, ±1'lerin
    sayısı azalır. Kalibre edilmiş histogram (h_cal) kapağın tahminidir; gözlenen (h_obs)
    ile arasındaki kaymadan β şöyle tahmin edilir (her düşük frekans modu için):

      β = [h_cal(1)·(h_obs(0) − h_cal(0)) + (h_obs(1) − h_cal(1))·(h_cal(2) − h_cal(1))]
          / [h_cal(1)² + (h_cal(2) − h_cal(1))²]

    Girdi: calibrated_features çıktısı (son 72 değer histogramlardır).
    Çıktı (8): 5 modun β'sı, ortalaması, global sıfır oranı farkı ve global ±1 oranı farkı.
    """
    h = np.atleast_2d(cc)[:, 2 * N_FEATURES:]
    obs, cal = h[:, :36], h[:, 36:]
    betas = []
    for m in range(len(HIST_MODES)):
        o, c = obs[:, 11 + 5 * m:16 + 5 * m], cal[:, 11 + 5 * m:16 + 5 * m]   # değerler -2..2
        h0o, h1o = o[:, 2], o[:, 1] + o[:, 3]
        h0c, h1c, h2c = c[:, 2], c[:, 1] + c[:, 3], c[:, 0] + c[:, 4]
        num = h1c * (h0o - h0c) + (h1o - h1c) * (h2c - h1c)
        den = h1c ** 2 + (h2c - h1c) ** 2 + 1e-12
        betas.append(num / den)
    b = np.column_stack(betas)
    zero_shift = obs[:, 5] - cal[:, 5]                             # global: değer 0
    one_shift = (obs[:, 4] + obs[:, 6]) - (cal[:, 4] + cal[:, 6])   # global: değer ±1
    out = np.column_stack([b, b.mean(axis=1), zero_shift, one_shift])
    return out[0] if np.ndim(cc) == 1 else out


def calibrated_beta_features(coeffs: np.ndarray, quant: np.ndarray) -> np.ndarray:
    """cc1368 + F5 β özellikleri = 1376 (F5 uzmanı için)."""
    cc = calibrated_features(coeffs, quant)
    return np.concatenate([cc, f5_beta(cc)])

# Özellik setleri: model dosyası hangi seti kullandığını kaydeder
FEATURE_SETS = {
    "markov648": lambda c, q: markov_features(c),
    "cc1368": calibrated_features,
    "ccbeta1376": calibrated_beta_features,
}


def extract(path: str | Path, feature_set: str = "markov648") -> np.ndarray:
    """Bir JPEG dosyasının seçilen özellik setindeki vektörü (luminans / Y bileşeni)."""
    y = parse_jpeg(Path(path).read_bytes()).components[0]
    return FEATURE_SETS[feature_set](y.coeffs, y.quant)
