"""JPEG steganografi algoritmalarının simülatörleri (yalnızca test verisi üretimi için).

Gerçek araçlar dosya yazar; biz aynı matematiği doğrudan kuantize DCT katsayıları
üzerinde uygularız. Model de yalnızca katsayılara baktığı için sonuç aynıdır, üstelik
her algoritmanın tam olarak neyi değiştirdiğini kontrol edebiliriz.
Yük: rastgele bitler (şifreli veri istatistiksel olarak rastgeleden ayırt edilemez).

Hepsi (blok_y, blok_x, 8, 8) katsayı dizisi alır, değiştirilmiş KOPYAYI döndürür.
Kapasite yetmezse CapacityError fırlatır (steghide'ın "cover file is too short" hatası gibi).

  • JSteg (Upham, 1993)  : 0 ve 1 olmayan AC katsayılarının LSB'sini SIRAYLA mesaj bitiyle
                           değiştirir. Basit, değer çiftlerini eşitler → ki-kare yakalar.
  • ±1 gömme             : Rastgele sırada seçilen sıfır-dışı katsayının paritesi mesaj
                           bitine uymuyorsa rastgele +1 / −1 ekler (LSB eşleştirme).
                           Çiftleri eşitlemez → ki-kare yakalayamaz.
  • F5 (Westfeld, 2001)  : Katsayının mutlak değerini 1 azaltır (asla artırmaz) ve
                           "matris kodlama" ile k bitlik mesajı n = 2^k − 1 katsayıdan en
                           fazla BİRİNİ değiştirerek gömer → çok az değişiklik yapar.
"""
from __future__ import annotations

import numpy as np

from stegoguard.jpeg_parser import ZIGZAG


class CapacityError(ValueError):
    pass


def _ac_view(coeffs: np.ndarray, zigzag: bool = False) -> np.ndarray:
    """AC katsayılarının düz (kopya) listesi: bloklar satır sırasıyla, DC hariç."""
    flat = coeffs.reshape(-1, 64)
    order = ZIGZAG[1:] if zigzag else np.arange(1, 64)
    return flat[:, order].ravel().copy(), order


def _put_ac(coeffs: np.ndarray, ac: np.ndarray, order: np.ndarray) -> np.ndarray:
    out = coeffs.reshape(-1, 64).copy()
    out[:, order] = ac.reshape(out.shape[0], -1)
    return out.reshape(coeffs.shape)


def _bits(n_bits: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, 2, n_bits)


# --------------------------------------------------------------------------- JSteg
def jsteg(coeffs: np.ndarray, payload_bytes: int, rng: np.random.Generator) -> np.ndarray:
    ac, order = _ac_view(coeffs, zigzag=True)           # dosyadaki sırayla (zigzag)
    usable = np.flatnonzero((ac != 0) & (ac != 1))
    bits = _bits(8 * payload_bytes, rng)
    if bits.size > usable.size:
        raise CapacityError(f"JSteg kapasitesi {usable.size // 8} bayt")
    pos = usable[:bits.size]                             # sıralı (permütasyon yok)
    ac[pos] = (ac[pos] & ~1) | bits                      # LSB değiştirme
    return _put_ac(coeffs, ac, order)


# --------------------------------------------------------------------------- ±1
def plus_minus_one(coeffs: np.ndarray, payload_bytes: int, rng: np.random.Generator) -> np.ndarray:
    ac, order = _ac_view(coeffs)
    nz = rng.permutation(np.flatnonzero(ac != 0))       # parolaya bağlı rastgele sıra
    bits = _bits(8 * payload_bytes, rng)
    if bits.size > nz.size:
        raise CapacityError(f"±1 kapasitesi {nz.size // 8} bayt")
    pos = nz[:bits.size]
    c = ac[pos]
    wrong = (np.abs(c) & 1) != bits                      # parite yanlışsa değiştir
    step = rng.choice([-1, 1], size=c.size)
    step[np.abs(c) == 1] = np.sign(c[np.abs(c) == 1])    # ±1 → ±2 (sıfıra düşürme)
    c[wrong] += step[wrong]
    ac[pos] = c
    return _put_ac(coeffs, ac, order)


# --------------------------------------------------------------------------- F5
def _f5_bit(c: int) -> int:
    """F5'in tanımladığı 'LSB': pozitifte c mod 2, negatifte tersi."""
    return (c & 1) if c > 0 else 1 - ((-c) & 1)


def f5(coeffs: np.ndarray, payload_bytes: int, rng: np.random.Generator) -> np.ndarray:
    ac, order = _ac_view(coeffs)
    perm = rng.permutation(ac.size)
    msg = _bits(8 * payload_bytes, rng)

    # k seçimi: yükü taşıyabilen en büyük k (daha büyük k = daha az değişiklik)
    nonzero = int((ac != 0).sum())
    usable = nonzero - 0.51 * int((np.abs(ac) == 1).sum())   # büzülme (shrinkage) payı
    k = next((k for k in range(7, 0, -1) if msg.size <= usable * k / (2 ** k - 1)), None)
    if k is None:
        raise CapacityError(f"F5 kapasitesi ~{int(usable) // 8} bayt")
    n = 2 ** k - 1

    vals = ac[perm].tolist()          # permütasyon sırasında katsayı değerleri
    p = 0                             # sıradaki aday katsayı
    for g in range(0, msg.size, k):
        chunk = msg[g:g + k]
        m = int("".join(map(str, chunk)).ljust(k, "0"), 2)
        while True:
            group = []                # bu gruptaki n sıfır-dışı katsayının indeksleri
            q = p
            while len(group) < n and q < len(vals):
                if vals[q] != 0:
                    group.append(q)
                q += 1
            if len(group) < n:
                raise CapacityError("F5: katsayılar tükendi")
            h = 0
            for i, idx in enumerate(group, 1):
                if _f5_bit(vals[idx]):
                    h ^= i
            s = h ^ m
            if s == 0:
                p = q
                break
            idx = group[s - 1]
            vals[idx] -= 1 if vals[idx] > 0 else -1     # mutlak değeri 1 azalt
            if vals[idx] != 0:
                p = q
                break
            # büzülme: katsayı 0 oldu, alıcı onu görmez → aynı biti yeniden göm
    ac[perm] = np.array(vals, dtype=ac.dtype)
    return _put_ac(coeffs, ac, order)


def f5_extract(stego: np.ndarray, perm: np.ndarray, k: int, n_bits: int) -> np.ndarray:
    """Alıcı tarafı: aynı permütasyon ve k ile mesajı geri okur (doğrulama için)."""
    ac, _ = _ac_view(stego)
    vals = ac[perm].tolist()
    nz = [v for v in vals if v != 0]          # alıcı sıfırları zaten atlar
    n = 2 ** k - 1
    out = []
    for g in range(0, len(nz) - n + 1, n):
        h = 0
        for i, v in enumerate(nz[g:g + n], 1):
            if _f5_bit(v):
                h ^= i
        out += [int(b) for b in format(h, f"0{k}b")]
        if len(out) >= n_bits:
            break
    return np.array(out[:n_bits])


ALGORITHMS = {"jsteg": jsteg, "pm1": plus_minus_one, "f5": f5}
