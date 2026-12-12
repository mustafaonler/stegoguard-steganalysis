"""StegoGuard web arayüzü – Python'un yerleşik HTTP sunucusuyla (ek kurulum gerekmez).

  python -m stegoguard web            → http://127.0.0.1:8000

Sunucu yalnızca bu bilgisayardan erişilebilir (127.0.0.1). Tarayıcıdaki sayfa
(static/index.html) görselleri JSON içinde base64 olarak gönderir; sunucu komut satırıyla
AYNI fonksiyonları (run_blind, run_baseline) çağırır ve raporu JSON olarak döndürür.

Uç noktalar (API):
  GET  /                         → arayüz sayfası
  POST /api/blind                → {"files": [{"name": ..., "data": base64}, ...]}
  POST /api/baseline             → {"clean": {...}, "suspect": {...}}
  GET  /results/<id>/<dosya>.png → analizin ürettiği grafikler
"""
from __future__ import annotations

import base64
import json
import re
import shutil
import tempfile
import threading
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .baseline import run_baseline
from .blind import run_blind
from .io_utils import _json_default

STATIC = Path(__file__).resolve().parent / "static"
RESULTS = Path(__file__).resolve().parents[1] / "reports" / "web"
MAX_BODY = 80 * 1024 * 1024           # en fazla 80 MB istek (base64 ile ~60 MB görsel)
_ID = re.compile(r"^[0-9a-f]{32}$")
_PNG = re.compile(r"^[\w.-]+\.png$")
_lock = threading.Lock()              # analizler işlemciyi yoğun kullanır: sırayla çalıştır


def _save_upload(item: dict, folder: Path) -> tuple[Path, str]:
    """base64 görseli geçici klasöre yazar; (dosya yolu, kullanıcının verdiği ad)."""
    name = Path(str(item.get("name") or "gorsel")).name[:120]
    data = base64.b64decode(item["data"], validate=True)
    suffix = Path(name).suffix.lower() if re.fullmatch(r"\.\w{1,5}", Path(name).suffix) else ""
    path = folder / f"{uuid.uuid4().hex}{suffix}"
    path.write_bytes(data)
    return path, name


def _figures(run_id: str, out: Path) -> list[str]:
    return [f"/results/{run_id}/{p.relative_to(RESULTS / run_id).as_posix()}"
            for p in sorted(out.rglob("*.png"))]


def analyze_blind(payload: dict) -> dict:
    run_id = uuid.uuid4().hex
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, item in enumerate(payload.get("files", [])):
            path, name = _save_upload(item, Path(tmp))
            out = RESULTS / run_id / str(i)
            try:
                with _lock:
                    report = run_blind(str(path), str(out))
            except (OSError, ValueError, NotImplementedError) as e:
                results.append({"name": name, "error": str(e)})
                continue
            report["file"]["path"] = name
            results.append({"name": name, "report": report, "figures": _figures(run_id, out)})
    return {"results": results}


def analyze_baseline(payload: dict) -> dict:
    run_id = uuid.uuid4().hex
    out = RESULTS / run_id
    with tempfile.TemporaryDirectory() as tmp:
        clean, clean_name = _save_upload(payload["clean"], Path(tmp))
        suspect, suspect_name = _save_upload(payload["suspect"], Path(tmp))
        with _lock:
            report = run_baseline(str(clean), str(suspect), str(out))
    report["clean"]["path"], report["suspect"]["path"] = clean_name, suspect_name
    return {"report": report, "figures": _figures(run_id, out)}


class Handler(BaseHTTPRequestHandler):
    server_version = "StegoGuard"

    def log_message(self, fmt, *args):            # konsolu yalnızca kısa satırlarla doldur
        print(f" {self.command} {self.path.split('?')[0]} → {args[1] if len(args) > 1 else ''}")

    def _send(self, status: int, body: bytes, ctype: str):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False, default=_json_default).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            return self._send(200, (STATIC / "index.html").read_bytes(), "text/html; charset=utf-8")
        parts = path.strip("/").split("/")
        # /results/<id>/<alt klasör?>/<dosya>.png – yol dışına çıkmayı engelle
        if len(parts) in (3, 4) and parts[0] == "results" and _ID.match(parts[1]) and _PNG.match(parts[-1]) \
                and all(re.fullmatch(r"\d{1,3}", p) for p in parts[2:-1]):
            f = RESULTS.joinpath(*parts[1:])
            if f.is_file():
                return self._send(200, f.read_bytes(), "image/png")
        self._json(404, {"error": "Bulunamadı"})

    def do_POST(self):
        routes = {"/api/blind": analyze_blind, "/api/baseline": analyze_baseline}
        fn = routes.get(self.path.split("?")[0])
        if fn is None:
            return self._json(404, {"error": "Bilinmeyen uç nokta"})
        length = int(self.headers.get("Content-Length") or 0)
        if not 0 < length <= MAX_BODY:
            return self._json(413, {"error": f"İstek boyutu 1 B – {MAX_BODY // 2**20} MB olmalı"})
        try:
            payload = json.loads(self.rfile.read(length))
            self._json(200, fn(payload))
        except (KeyError, TypeError, ValueError) as e:      # bozuk JSON/base64, eksik alan, okunamayan görsel
            self._json(400, {"error": f"Geçersiz istek veya görsel: {e}"})
        except Exception as e:                               # beklenmeyen hata: sunucu çalışmaya devam etsin
            self._json(500, {"error": f"{type(e).__name__}: {e}"})


def serve(port: int = 8000, open_browser: bool = True) -> None:
    shutil.rmtree(RESULTS, ignore_errors=True)       # önceki oturumun grafiklerini temizle
    RESULTS.mkdir(parents=True, exist_ok=True)
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    url = f"http://127.0.0.1:{port}"
    print(f" StegoGuard arayüzü: {url}   (durdurmak için Ctrl+C)")
    if open_browser:
        threading.Timer(0.5, webbrowser.open, [url]).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n Sunucu durduruldu.")
    finally:
        httpd.server_close()
