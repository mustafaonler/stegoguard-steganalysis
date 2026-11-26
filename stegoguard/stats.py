"""İstatistiksel çekirdek: ki-kare dağılımı ve steganaliz test istatistikleri.

SciPy bağımlılığı olmaması için ki-kare kuyruk olasılığı, düzenlenmiş eksik gama
fonksiyonu üzerinden (Numerical Recipes, gser/gcf) hesaplanır.
"""
from __future__ import annotations

import math

import numpy as np


def _gamma_q(a: float, x: float) -> float:
    """Düzenlenmiş üst eksik gama Q(a, x)."""
    if x <= 0:
        return 1.0
    gln = math.lgamma(a)
    if x < a + 1:   # seri açılımı -> P, Q = 1 - P
        ap, s = a, 1.0 / a
        d = s
        for _ in range(10000):
            ap += 1
            d *= x / ap
            s += d
            if abs(d) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * math.exp(-x + a * math.log(x) - gln))
    # sürekli kesir (Lentz)
    b = x + 1 - a
    c = 1e300
    d = 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - gln) * h


def chi2_sf(chi: float, df: int) -> float:
    """P(X >= chi), X ~ χ²(df)."""
    return _gamma_q(df / 2.0, chi / 2.0)


def _pair_histograms(values: np.ndarray, exclude=()) -> tuple[np.ndarray, np.ndarray]:
    """Değer çiftleri (2k, 2k+1) için (çift, tek) frekans dizileri (PoV – Pairs of Values)."""
    v = np.asarray(values).ravel().astype(np.int64)
    if len(exclude):
        v = v[~np.isin(v, exclude)]
    if v.size == 0:
        return np.zeros(0), np.zeros(0)
    off = -int(v.min())
    off += off % 2           # çift kaydırma pariteyi (LSB'yi) korur
    h = np.bincount(v + off)
    if h.size % 2:
        h = np.append(h, 0)
    return h[0::2].astype(np.float64), h[1::2].astype(np.float64)


def chi_square_attack(values: np.ndarray, exclude=()) -> dict:
    """Westfeld & Pfitzmann (1999) ki-kare saldırısı.

    LSB-değiştirme (LSB replacement) gömme, rastgele (şifreli) mesaj bitleri yüzünden her
    (2k, 2k+1) çiftinin frekanslarını birbirine eşitler. H0 = "çiftler eşit" hipotezinin
    p-değeri 1'e yakınsa çiftler şüpheli derecede dengelidir -> gömme belirtisi.
    Bu, "kusursuz %50 dağılım" sezgisinin istatistiksel olarak doğru ifadesidir.
    """
    even, odd = _pair_histograms(values, exclude)
    exp = (even + odd) / 2
    m = exp >= 5               # ki-kare yaklaşımı için yeterli beklenen frekans
    if m.sum() < 2:
        return {"chi2": None, "df": 0, "p": None}
    chi = float((((even[m] - exp[m]) ** 2) / exp[m]).sum())
    df = int(m.sum() - 1)
    return {"chi2": chi, "df": df, "p": chi2_sf(chi, df)}


def chi_square_sliding(values: np.ndarray, steps: int = 100, exclude=()) -> tuple[list, list]:
    """Verinin ilk %x'i için ki-kare p-değeri eğrisi (sıralı gömme bölgesini ortaya çıkarır)."""
    v = np.asarray(values).ravel()
    if len(exclude):
        v = v[~np.isin(v, exclude)]
    xs, ps = [], []
    for i in range(1, steps + 1):
        n = max(1, v.size * i // steps)
        r = chi_square_attack(v[:n])
        xs.append(100.0 * i / steps)
        ps.append(r["p"] if r["p"] is not None else float("nan"))
    return xs, ps


def pair_imbalance_index(values: np.ndarray, exclude=()) -> float | None:
    """PII = Σ|n(2k) - n(2k+1)| / Σ(n(2k) + n(2k+1)).

    Doğal görüntülerde histogram pürüzlü/eğimli olduğu için PII > 0'dır. Şifreli veri ile
    tam kapasite LSB değiştirme, PII'yi 0'a çeker.
    """
    even, odd = _pair_histograms(values, exclude)
    tot = (even + odd).sum()
    return None if tot == 0 else float(np.abs(even - odd).sum() / tot)


def rs_analysis(channel: np.ndarray, mask=(0, 1, 1, 0)) -> dict:
    """Fridrich, Goljan & Du (2001) RS steganalizi.

    Piksel grupları, bir "pürüzlülük" fonksiyonuna göre Regular/Singular olarak sınıflanır.
    Doğal görüntüde R_M ≈ R_-M ve S_M ≈ S_-M'dir; LSB değiştirme bu simetriyi bozar.
    Dönüş: tahmini gömme oranı p (0 = temiz, 1 = tüm piksellerin LSB'si mesaj taşıyor).
    """
    x = channel.astype(np.int32)
    w = (x.shape[1] // 4) * 4
    g = x[:, :w].reshape(-1, 4)
    m = np.array(mask, bool)

    def f(gr):
        return np.abs(np.diff(gr, axis=1)).sum(axis=1)

    def rs(gr):
        f0 = f(gr)
        pos = gr.copy()
        pos[:, m] ^= 1                              # F1 : 2k <-> 2k+1
        neg = gr.copy()
        neg[:, m] = ((neg[:, m] + 1) ^ 1) - 1       # F-1: 2k-1 <-> 2k
        fp, fn = f(pos), f(neg)
        return ((fp > f0).mean(), (fp < f0).mean(), (fn > f0).mean(), (fn < f0).mean())

    rm, sm, rnm, snm = rs(g)
    rm1, sm1, rnm1, snm1 = rs(g ^ 1)               # tüm LSB'ler çevrilmiş görüntü
    d0, d1 = rm - sm, rm1 - sm1
    dn0, dn1 = rnm - snm, rnm1 - snm1
    a = 2 * (d1 + d0)
    b = dn0 - dn1 - d1 - 3 * d0
    c = d0 - dn0
    if abs(a) < 1e-12:
        z = -c / b if abs(b) > 1e-12 else 0.0
    else:
        disc = b * b - 4 * a * c
        if disc < 0:
            z = -b / (2 * a)
        else:
            r1 = (-b + math.sqrt(disc)) / (2 * a)
            r2 = (-b - math.sqrt(disc)) / (2 * a)
            z = r1 if abs(r1) < abs(r2) else r2
    p = z / (z - 0.5) if abs(z - 0.5) > 1e-12 else 1.0
    # Tam kapasitede z -> 1/2 tekilliğine yaklaşır ve ham tahmin iki yönde de patlar
    # (temiz görüntüde |p| ≈ 0). |p| > 1 bu yüzden "doymuş" = tam kapasite demektir.
    est = 1.0 if abs(p) > 1 else max(p, 0.0)
    return {"p_estimate": float(est), "p_raw": float(p), "R_m": float(rm), "S_m": float(sm),
            "R_-m": float(rnm), "S_-m": float(snm)}
