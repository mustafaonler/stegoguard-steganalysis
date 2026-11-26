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
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .jpeg_parser import parse_jpeg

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
