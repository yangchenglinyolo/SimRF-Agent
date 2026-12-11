"""Loopback-only HTTP API and buildless frontend; no third-party web runtime."""
from __future__ import annotations

import json
import mimetypes
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from tools.studio.core import Studio

STATIC = Path(__file__).parent / "web"


def make_server(port=8765, studio=None):
    engine = studio
    token = secrets.token_urlsafe(32)

    class Handler(BaseHTTPRequestHandler):
        def send(self, value, status=200, mime="application/json; charset=utf-8", download=None):
            body = value if isinstance(value, bytes) else (
                json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8") if mime.startswith("application/json")
                else value.encode("utf-8"))
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-src 'self'; connect-src 'self'; object-src 'none'; frame-ancestors 'self'")
            if download:
                self.send_header("Content-Disposition", "attachment; filename=artifact" + Path(download).suffix)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            try:
                allowed_hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
                if self.headers.get("Host") not in allowed_hosts:
                    return self.send({"error": "仅允许本机访问"}, 403)
                url = urlparse(self.path)
                parts = url.path.strip("/").split("/")
                query = parse_qs(url.query)
                if url.path == "/api/bootstrap":
                    return self.send({"app": "RFDesignBench Studio", "token": token,
                                      "sessions": engine.sessions(), "config": engine.public_config()})
                if len(parts) >= 3 and parts[:2] == ["api", "sessions"]:
                    sid = parts[2]
                    if len(parts) == 3:
                        return self.send(engine.view(sid))
                    if parts[3] == "svg":
                        return self.send(engine.svg(sid, query.get("kind", ["layout"])[0]), mime="image/svg+xml; charset=utf-8")
                    if parts[3] == "artifacts":
                        return self.send(engine.artifacts(sid))
                    if parts[3] == "curves":
                        return self.send(engine.curves(sid, query.get("path", [""])[0]))
                    if parts[3] == "file":
                        relative = query.get("path", [""])[0]
                        path = engine.artifact_path(sid, relative)
                        mime = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
                        # HTML is downloaded; previews only render images, never active solver HTML.
                        inline = path.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg", ".webp"}
                        return self.send(path.read_bytes(), mime=mime, download=None if inline else path.name)
                name = "index.html" if url.path == "/" else unquote(url.path).lstrip("/")
                path = (STATIC / name).resolve()
                if not path.is_relative_to(STATIC.resolve()) or not path.is_file():
                    return self.send({"error": "页面不存在"}, 404)
                return self.send(path.read_bytes(), mime=(mimetypes.guess_type(path.name)[0] or "text/plain") + "; charset=utf-8")
            except (ValueError, OSError, KeyError) as exc:
                self.send({"error": engine.safe_error(exc)}, 400)

        def do_POST(self):
            try:
                expected = {f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}"}
                if self.headers.get("X-Studio-Token") != token or self.headers.get("Origin", next(iter(expected))) not in expected:
                    return self.send({"error": "请求校验失败，请刷新页面"}, 403)
                if not self.headers.get("Content-Type", "").startswith("application/json"):
                    return self.send({"error": "需要 JSON 请求"}, 415)
                length = int(self.headers.get("Content-Length", "0"))
                if not 0 < length <= 65536:
                    return self.send({"error": "请求大小无效"}, 400)
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise ValueError("请求必须为 JSON 对象")
                parts = urlparse(self.path).path.strip("/").split("/")
                if parts == ["api", "config"]:
                    return self.send(engine.configure(payload))
                if parts == ["api", "sessions"]:
                    return self.send(engine.create(), 201)
                if len(parts) == 4 and parts[:2] == ["api", "sessions"]:
                    sid, operation = parts[2:]
                    if operation == "chat":
                        return self.send(engine.start_chat(sid, payload.get("message")), 202)
                    if operation == "params":
                        return self.send(engine.update_params(sid, payload.get("patch", {})))
                    if operation == "run":
                        return self.send(engine.start_run(sid, payload), 202)
                    if operation == "cancel":
                        return self.send(engine.cancel(sid), 202)
                return self.send({"error": "接口不存在"}, 404)
            except (ValueError, OSError, KeyError, TypeError) as exc:
                self.send({"error": engine.safe_error(exc)}, 400)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    engine = engine or Studio()
    return server
