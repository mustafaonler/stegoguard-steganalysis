"""Dosya okuma/yazma ve adli bilişim (forensic) kimlik bilgileri."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


def read_bytes(path: str | Path) -> bytes:
    return Path(path).read_bytes()


def detect_format(data: bytes) -> str:
    if data[:2] == b"\xff\xd8":
        return "jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "png"
    if data[:2] == b"BM":
        return "bmp"
    return "unknown"


def load_pixels(data: bytes) -> np.ndarray:
    """Pikselleri *olduğu gibi* çözer.

    - IMREAD_UNCHANGED: kanal sayısı korunur (gri, BGR, BGRA – alfa da veri taşıyabilir).
    - IMREAD_IGNORE_ORIENTATION: EXIF döndürmesi uygulanmaz; aksi halde iki dosyanın
      piksel matrisleri hizalanmayabilirdi.
    - np.frombuffer + imdecode: Windows'ta Türkçe karakterli yollarda cv2.imread çalışmaz.
    """
    img = cv2.imdecode(np.frombuffer(data, np.uint8),
                       cv2.IMREAD_UNCHANGED | cv2.IMREAD_IGNORE_ORIENTATION)
    if img is None:
        raise ValueError("Görüntü çözülemedi")
    if img.dtype != np.uint8:
        raise ValueError(f"Yalnızca 8-bit görüntüler destekleniyor (bulunan: {img.dtype})")
    return img


def channels(img: np.ndarray) -> list[tuple[str, np.ndarray]]:
    if img.ndim == 2:
        return [("Gray", img)]
    names = ["B", "G", "R", "A"][:img.shape[2]]
    return [(n, img[..., i]) for i, n in enumerate(names)]


def file_info(path: str | Path, data: bytes) -> dict:
    return {
        "path": str(path),
        "size_bytes": len(data),
        "format": detect_format(data),
        "md5": hashlib.md5(data).hexdigest(),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def png_trailing_bytes(data: bytes) -> int:
    i = data.rfind(b"IEND")
    return -1 if i < 0 else len(data) - (i + 8)   # 4 bayt tip + 4 bayt CRC


def save_image(path: Path, img: np.ndarray) -> str:
    """cv2.imwrite Unicode yolları desteklemediği için imencode + tofile."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"Yazılamadı: {path}")
    buf.tofile(str(path))
    return path.name


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default),
                    encoding="utf-8")


def _json_default(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))
