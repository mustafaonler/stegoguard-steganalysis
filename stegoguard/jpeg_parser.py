"""Saf Python/NumPy baseline JPEG ayrıştırıcı.

OpenCV bir JPEG'i açtığında bize *çözülmüş pikselleri* verir; steghide, JSteg, F5
gibi araçların asıl oynadığı *kuantize DCT katsayılarına* erişim sağlamaz. Bu modül
dosyayı Huffman seviyesinde çözerek katsayıları kayıpsız (bit-tam) çıkarır.

Destek: baseline / extended sequential (SOF0, SOF1), 8-bit, Huffman, her türlü
örnekleme faktörü, restart aralıkları. Progressive / aritmetik / lossless JPEG
desteklenmez (NotImplementedError).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

# zigzag sırasındaki k. katsayının 8x8 bloktaki doğal (satır-öncelikli) indeksi
ZIGZAG = np.array([
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
], dtype=np.intp)

MARKER_NAMES = {
    0xC0: "SOF0", 0xC1: "SOF1", 0xC2: "SOF2", 0xC3: "SOF3", 0xC4: "DHT",
    0xC5: "SOF5", 0xC6: "SOF6", 0xC7: "SOF7", 0xC9: "SOF9", 0xCA: "SOF10",
    0xCB: "SOF11", 0xCC: "DAC", 0xCD: "SOF13", 0xCE: "SOF14", 0xCF: "SOF15",
    0xD8: "SOI", 0xD9: "EOI", 0xDA: "SOS", 0xDB: "DQT", 0xDD: "DRI", 0xFE: "COM",
    **{0xE0 + i: f"APP{i}" for i in range(16)},
}
_UNSUPPORTED_SOF = {0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


@dataclass
class Component:
    cid: int
    h: int
    v: int
    tq: int
    blocks_w: int = 0          # bileşenin gerçek (dolgusuz) blok sayısı
    blocks_h: int = 0
    quant: np.ndarray | None = None    # (8, 8) doğal sıra
    coeffs: np.ndarray | None = None   # (blocks_h, blocks_w, 8, 8) int32, kuantize

    @property
    def name(self) -> str:
        return {1: "Y", 2: "Cb", 3: "Cr"}.get(self.cid, f"C{self.cid}")


@dataclass
class Segment:
    name: str
    offset: int
    length: int
    info: str = ""


@dataclass
class JpegData:
    width: int
    height: int
    components: list[Component]
    segments: list[Segment] = field(default_factory=list)
    restart_interval: int = 0
    eoi_offset: int = -1
    trailing_bytes: int = 0     # EOI sonrasında kalan bayt (eklenmiş veri şüphesi)


class _Huffman:
    """16-bit pencereyle tek adımda çözülen arama tablosu."""

    def __init__(self, counts: bytes, symbols: bytes):
        sym = np.zeros(1 << 16, np.int32)
        ln = np.zeros(1 << 16, np.int32)   # 0 = geçersiz kod
        code = k = 0
        for length in range(1, 17):
            for _ in range(counts[length - 1]):
                lo, hi = code << (16 - length), (code + 1) << (16 - length)
                sym[lo:hi] = symbols[k]
                ln[lo:hi] = length
                code += 1
                k += 1
            code <<= 1
        self.sym = sym.tolist()
        self.len = ln.tolist()


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _bit_windows(seg: bytes) -> np.ndarray:
    """Her bit konumundan başlayan 16-bitlik pencere (uint16)."""
    bits = np.unpackbits(np.frombuffer(seg, np.uint8))
    bits = np.concatenate([bits, np.ones(4096, np.uint8)])   # JPEG dolgu bitleri 1'dir
    n = bits.size - 16
    w = np.zeros(n, np.uint32)
    for k in range(16):
        w = (w << 1) | bits[k:k + n]
    return w.astype(np.uint16)


def _decode_scan(raw: bytes, scan, comps, mcux, mcuy, interleaved, restart, zz_out):
    """Bir taramanın entropi kodlu verisini çözer; katsayıları zz_out'a (zigzag) yazar."""
    if interleaved:
        template = [(ci, oy, ox, dc, ac, comps[ci].v, comps[ci].h)
                    for ci, dc, ac in scan
                    for oy in range(comps[ci].v) for ox in range(comps[ci].h)]
        total_mcus = mcux * mcuy
        cols = mcux
    else:
        ci, dc, ac = scan[0]
        template = [(ci, 0, 0, dc, ac, 1, 1)]
        cols = comps[ci].blocks_w
        total_mcus = cols * comps[ci].blocks_h

    segments = re.split(rb"\xff[\xd0-\xd7]", raw)
    per_seg = restart if restart else total_mcus
    mcu = 0
    for seg in segments:
        if mcu >= total_mcus:
            break
        w = _bit_windows(seg.replace(b"\xff\x00", b"\xff"))
        chunk = 1 << 18
        base, buf = 0, w[:chunk + 4096].tolist()
        pos = 0
        pred = [0] * len(comps)
        for _ in range(min(per_seg, total_mcus - mcu)):
            my, mx = divmod(mcu, cols)
            for ci, oy, ox, dc, ac, v, h in template:
                if pos - base > len(buf) - 2048:
                    base, buf = pos, w[pos:pos + chunk + 4096].tolist()
                # DC farkı
                x = buf[pos - base]
                ln = dc.len[x]
                if ln == 0:
                    raise ValueError("Geçersiz Huffman kodu (DC) – dosya bozuk olabilir")
                s = dc.sym[x]
                pos += ln
                diff = 0
                if s:
                    diff = buf[pos - base] >> (16 - s)
                    pos += s
                    if diff < (1 << (s - 1)):
                        diff -= (1 << s) - 1
                pred[ci] += diff
                blk = [0] * 64
                blk[0] = pred[ci]
                # AC katsayıları
                k = 1
                acs, acl = ac.sym, ac.len
                while k < 64:
                    x = buf[pos - base]
                    ln = acl[x]
                    if ln == 0:
                        raise ValueError("Geçersiz Huffman kodu (AC) – dosya bozuk olabilir")
                    rs = acs[x]
                    pos += ln
                    r, s = rs >> 4, rs & 15
                    if s == 0:
                        if r == 15:
                            k += 16
                            continue
                        break   # EOB
                    k += r
                    val = buf[pos - base] >> (16 - s)
                    pos += s
                    if val < (1 << (s - 1)):
                        val -= (1 << s) - 1
                    if k < 64:
                        blk[k] = val
                    k += 1
                zz_out[ci][my * v + oy, mx * h + ox] = blk
            mcu += 1


def _scan_end(data: bytes, pos: int) -> int:
    """Entropi kodlu verinin bittiği (bir sonraki gerçek işaretçinin) konumu."""
    while True:
        i = data.find(b"\xff", pos)
        if i < 0 or i + 1 >= len(data):
            return len(data)
        nxt = data[i + 1]
        if nxt == 0x00 or 0xD0 <= nxt <= 0xD7:
            pos = i + 2
            continue
        return i


def parse_jpeg(data: bytes, decode_coefficients: bool = True) -> JpegData:
    if data[:2] != b"\xff\xd8":
        raise ValueError("JPEG değil (SOI işaretçisi yok)")
    pos = 2
    qts: dict[int, np.ndarray] = {}
    dc_tabs: dict[int, _Huffman] = {}
    ac_tabs: dict[int, _Huffman] = {}
    comps: list[Component] = []
    jd = JpegData(0, 0, comps, [Segment("SOI", 0, 2)])
    zz: list[np.ndarray] = []
    mcux = mcuy = 0

    while pos < len(data):
        if data[pos] != 0xFF:
            raise ValueError(f"{pos} konumunda işaretçi bekleniyordu")
        while pos < len(data) and data[pos] == 0xFF:
            pos += 1
        if pos >= len(data):
            break
        m = data[pos]
        start = pos - 1
        pos += 1
        name = MARKER_NAMES.get(m, f"0x{m:02X}")
        if m == 0xD9:
            jd.segments.append(Segment("EOI", start, 2))
            jd.eoi_offset = start
            jd.trailing_bytes = len(data) - pos
            break
        if 0xD0 <= m <= 0xD7 or m == 0x01:
            jd.segments.append(Segment(name, start, 2))
            continue
        seglen = int.from_bytes(data[pos:pos + 2], "big")
        body = data[pos + 2:pos + seglen]
        pos += seglen
        seg = Segment(name, start, seglen + 2)
        jd.segments.append(seg)

        if m == 0xDB:    # DQT
            i = 0
            while i < len(body):
                pq, tq = body[i] >> 4, body[i] & 15
                i += 1
                if pq == 0:
                    vals = np.frombuffer(body[i:i + 64], np.uint8).astype(np.int32)
                    i += 64
                else:
                    vals = np.frombuffer(body[i:i + 128], ">u2").astype(np.int32)
                    i += 128
                q = np.zeros(64, np.int32)
                q[ZIGZAG] = vals
                qts[tq] = q.reshape(8, 8)
        elif m == 0xC4:  # DHT
            i = 0
            while i < len(body):
                tc, th = body[i] >> 4, body[i] & 15
                counts = body[i + 1:i + 17]
                n = sum(counts)
                symbols = body[i + 17:i + 17 + n]
                (dc_tabs if tc == 0 else ac_tabs)[th] = _Huffman(counts, symbols)
                i += 17 + n
        elif m in (0xC0, 0xC1):
            if body[0] != 8:
                raise NotImplementedError(f"{body[0]}-bit JPEG desteklenmiyor")
            jd.height = int.from_bytes(body[1:3], "big")
            jd.width = int.from_bytes(body[3:5], "big")
            for i in range(body[5]):
                cid, hv, tq = body[6 + 3 * i:9 + 3 * i]
                comps.append(Component(cid, hv >> 4, hv & 15, tq))
            hmax = max(c.h for c in comps)
            vmax = max(c.v for c in comps)
            mcux = _ceil_div(jd.width, 8 * hmax)
            mcuy = _ceil_div(jd.height, 8 * vmax)
            for c in comps:
                c.blocks_w = _ceil_div(_ceil_div(jd.width * c.h, hmax), 8)
                c.blocks_h = _ceil_div(_ceil_div(jd.height * c.v, vmax), 8)
                zz.append(np.zeros((mcuy * c.v, mcux * c.h, 64), np.int32))
            seg.info = f"{jd.width}x{jd.height}, " + ", ".join(
                f"{c.name}:{c.h}x{c.v}" for c in comps)
        elif m in _UNSUPPORTED_SOF:
            raise NotImplementedError(f"{name} (progressive/aritmetik/lossless) JPEG desteklenmiyor")
        elif m == 0xDD:
            jd.restart_interval = int.from_bytes(body[0:2], "big")
        elif m == 0xFE:
            seg.info = body[:60].decode("latin-1", "replace")
        elif 0xE0 <= m <= 0xEF:
            seg.info = body.split(b"\x00", 1)[0][:20].decode("latin-1", "replace")
        elif m == 0xDA:  # SOS
            ns = body[0]
            idx = {c.cid: i for i, c in enumerate(comps)}
            scan = []
            for i in range(ns):
                cid, t = body[1 + 2 * i], body[2 + 2 * i]
                scan.append((idx[cid], dc_tabs.get(t >> 4), ac_tabs.get(t & 15)))
            end = _scan_end(data, pos)
            if decode_coefficients:
                _decode_scan(data[pos:end], scan, comps, mcux, mcuy, ns > 1,
                             jd.restart_interval, zz)
            seg.info = f"entropi verisi {end - pos} bayt"
            pos = end

    for c, z in zip(comps, zz):
        c.quant = qts.get(c.tq)
        nat = np.zeros_like(z)
        nat[..., ZIGZAG] = z
        c.coeffs = nat.reshape(z.shape[0], z.shape[1], 8, 8)[:c.blocks_h, :c.blocks_w].copy()
    return jd


# --- DCT yardımcıları (JPEG'in DCT tanımı = ortonormal 8x8 DCT-II) -----------------
_u = np.arange(8)
DCT_MATRIX = np.sqrt(2 / 8) * np.cos((2 * _u[None, :] + 1) * _u[:, None] * np.pi / 16)
DCT_MATRIX[0] /= np.sqrt(2)


def coeffs_to_spatial(coeffs: np.ndarray, quant: np.ndarray) -> np.ndarray:
    """Kuantize katsayılar -> (dolgulu) uzamsal düzlem, float, 0..255 aralığına kırpılmamış."""
    deq = coeffs.astype(np.float64) * quant
    blocks = np.einsum("ux,...uv,vy->...xy", DCT_MATRIX, deq, DCT_MATRIX) + 128
    bh, bw = blocks.shape[:2]
    return blocks.transpose(0, 2, 1, 3).reshape(bh * 8, bw * 8)


def spatial_to_coeffs(plane: np.ndarray, quant: np.ndarray) -> np.ndarray:
    """Uzamsal düzlem -> 8x8 blok DCT -> kuantizasyon (yuvarlama)."""
    h, w = (plane.shape[0] // 8) * 8, (plane.shape[1] // 8) * 8
    blocks = plane[:h, :w].astype(np.float64).reshape(h // 8, 8, w // 8, 8).transpose(0, 2, 1, 3) - 128
    c = np.einsum("ux,...xy,vy->...uv", DCT_MATRIX, blocks, DCT_MATRIX)
    return np.round(c / quant).astype(np.int32)
