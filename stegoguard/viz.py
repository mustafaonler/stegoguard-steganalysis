"""OpenCV ile görselleştirme (matplotlib bağımlılığı yok).

Not: cv2.putText yalnızca ASCII çizebildiği için grafik etiketleri Türkçe karaktersizdir.
"""
from __future__ import annotations

import math

import cv2
import numpy as np


def to_bgr(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return img[..., :3].copy()
    return img.copy()


def upscale(img: np.ndarray, min_side: int = 512) -> np.ndarray:
    """Küçük görselleri piksel yapısını bozmadan (en yakın komşu) büyütür."""
    h, w = img.shape[:2]
    s = max(1, math.ceil(min_side / min(h, w)))
    return cv2.resize(img, (w * s, h * s), interpolation=cv2.INTER_NEAREST) if s > 1 else img


def heatmap(values: np.ndarray, size: tuple[int, int] | None = None) -> np.ndarray:
    v = values.astype(np.float64)
    vmax = v.max() if v.max() > 0 else 1.0
    img = np.uint8(np.clip(v / vmax * 255, 0, 255))
    if size is not None:
        img = cv2.resize(img, size, interpolation=cv2.INTER_NEAREST)
    return cv2.applyColorMap(img, cv2.COLORMAP_INFERNO)


def overlay(base: np.ndarray, mask: np.ndarray, color=(0, 0, 255), alpha: float = 0.85) -> np.ndarray:
    """Değişen pikselleri soluklaştırılmış orijinal üzerine renkli işaretler."""
    out = (to_bgr(base).astype(np.float64) * 0.45).astype(np.uint8)
    col = np.zeros_like(out)
    col[:] = color
    out[mask] = (alpha * col[mask] + (1 - alpha) * out[mask]).astype(np.uint8)
    return out


def blend_heatmap(base: np.ndarray, values: np.ndarray) -> np.ndarray:
    h, w = base.shape[:2]
    hm = heatmap(values, (w, h))
    out = (to_bgr(base).astype(np.float64) * 0.4).astype(np.uint8)
    nz = cv2.resize((values > 0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    out[nz] = hm[nz]
    return out


def grid_8x8(counts: np.ndarray, title: str, cell: int = 64) -> np.ndarray:
    """8x8 DCT frekans konumlarının (u, v) her birindeki sayıyı ısı haritası + sayı olarak çizer."""
    hm = heatmap(counts, (8 * cell, 8 * cell))
    pad = 40
    out = np.full((8 * cell + pad, 8 * cell, 3), 255, np.uint8)
    out[pad:] = hm
    cv2.putText(out, title, (6, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    vmax = counts.max() if counts.max() > 0 else 1
    for u in range(8):
        for v in range(8):
            txt = str(int(counts[u, v]))
            color = (0, 0, 0) if counts[u, v] > 0.6 * vmax else (255, 255, 255)
            cv2.putText(out, txt, (v * cell + 6, pad + u * cell + cell // 2 + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
    for i in range(1, 8):
        cv2.line(out, (i * cell, pad), (i * cell, pad + 8 * cell), (90, 90, 90), 1)
        cv2.line(out, (0, pad + i * cell), (8 * cell, pad + i * cell), (90, 90, 90), 1)
    return out


_PALETTE = [(200, 90, 30), (40, 120, 230), (60, 170, 60), (160, 60, 160)]


def line_plot(series: dict[str, tuple[list, list]], title: str, xlabel: str, ylabel: str,
              ylim=(0.0, 1.0), size=(900, 420), hline: float | None = None) -> np.ndarray:
    W, H = size
    l, r, t, b = 70, 20, 45, 55
    img = np.full((H, W, 3), 255, np.uint8)
    pw, ph = W - l - r, H - t - b
    allx = [x for xs, _ in series.values() for x in xs]
    x0, x1 = (min(allx), max(allx)) if allx else (0, 1)
    y0, y1 = ylim

    def px(x, y):
        return (int(l + (x - x0) / (x1 - x0 or 1) * pw), int(t + ph - (y - y0) / (y1 - y0) * ph))

    for i in range(6):
        yv = y0 + (y1 - y0) * i / 5
        _, yy = px(x0, yv)
        cv2.line(img, (l, yy), (l + pw, yy), (225, 225, 225), 1)
        cv2.putText(img, f"{yv:.1f}", (l - 45, yy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    for i in range(11):
        xv = x0 + (x1 - x0) * i / 10
        xx, _ = px(xv, y0)
        cv2.putText(img, f"{xv:.0f}", (xx - 10, t + ph + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.rectangle(img, (l, t), (l + pw, t + ph), (0, 0, 0), 1)
    if hline is not None:
        _, yy = px(x0, hline)
        cv2.line(img, (l, yy), (l + pw, yy), (0, 0, 200), 1, cv2.LINE_AA)
    for k, (name, (xs, ys)) in enumerate(series.items()):
        col = _PALETTE[k % len(_PALETTE)]
        pts = [px(x, min(max(y, y0), y1)) for x, y in zip(xs, ys) if y == y]   # NaN atla
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts, np.int32)], False, col, 2, cv2.LINE_AA)
        cv2.putText(img, name, (l + 10 + 200 * k, t + ph + 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    cv2.putText(img, title, (l, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, xlabel, (l + pw - 230, H - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(img, ylabel, (6, t - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60, 60, 60), 1, cv2.LINE_AA)
    return img


def lsb_plane(img: np.ndarray) -> np.ndarray:
    """Westfeld'in görsel saldırısı: LSB düzlemini 0/255'e ölçekler (kanal kanal, yan yana)."""
    chans = [img] if img.ndim == 2 else [img[..., i] for i in range(img.shape[2])]
    tiles = [((c & 1) * 255).astype(np.uint8) for c in chans]
    sep = np.full((img.shape[0], 4), 128, np.uint8)
    row = tiles[0]
    for t in tiles[1:]:
        row = np.hstack([row, sep, t])
    return row
