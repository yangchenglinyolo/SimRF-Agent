"""Same-origin, loopback HTTP interface for the project's RF tools and HFSS job queue."""
import argparse
import hashlib
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import re
import secrets
import shutil
import socket
import sqlite3
import subprocess
import sys
import time
import webbrowser

from phase1.rf_tool.evaluate_sparameters import evaluate_sparameters
from . import capabilities, device_families, jobs, knowledge, m1_m4_tools, web_data


WEB = Path(__file__).resolve().with_name("web")
IDENTITY = {"service": "rf-agent-workbench", "api_version": 1,
            "workspace": hashlib.sha256(str(WEB.parent.parent).casefold().encode("utf-8")).hexdigest()}
DEFAULT_PORT = 8877
DEVICE_API_VERSION = 5
SESSIONS_ROOT = (WEB.parent.parent / "runs" / "rf_sessions").resolve()
SESSION_ID_RE = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}"


def _list_dsh_sessions():
    if not SESSIONS_ROOT.is_dir():
        return []
    rows = []
    for entry in sorted(SESSIONS_ROOT.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
        if not entry.is_dir() or not re.fullmatch(SESSION_ID_RE, entry.name):
            continue
        meta_path = entry / "meta.json"
        events_path = entry / "events.jsonl"
        stream_path = entry / "stream.jsonl"
        meta = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))
            except Exception:
                meta = {}
        raw_path = events_path if events_path.is_file() else (stream_path if stream_path.is_file() else None)
        ev_count = 0
        tool_count = 0
        if raw_path is not None:
            for ln in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
                if not ln.strip():
                    continue
                ev_count += 1
                if '"tool_call"' in ln or '"dsh_tool_call"' in ln:
                    tool_count += 1
        rows.append({
            "session_id": entry.name,
            "title": meta.get("title") or entry.name,
            "device_id": meta.get("device_id"),
            "model": meta.get("model") or "magpie/default",
            "phase": meta.get("phase") or ("live" if events_path.is_file() else "archived"),
            "status": meta.get("status") or ("completed" if stream_path.is_file() else "pending"),
            "started_at": meta.get("started_at"),
            "updated_at": meta.get("updated_at"),
            "job_id": meta.get("job_id"),
            "job_state": meta.get("job_state"),
            "event_count": ev_count,
            "tool_calls_count": tool_count,
            "mtime": entry.stat().st_mtime,
        })
    return rows


def _read_dsh_session(session_id):
    folder = (SESSIONS_ROOT / session_id).resolve()
    if folder.parent != SESSIONS_ROOT or not folder.is_dir():
        raise FileNotFoundError(session_id)
    meta_path = folder / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.is_file() else {"session_id": session_id}
    events_path = folder / "events.jsonl"
    stream_path = folder / "stream.jsonl"
    raw_file = events_path if events_path.is_file() else stream_path
    events = []
    if raw_file.is_file():
        for idx, line in enumerate(raw_file.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                events.append({"seq": idx, "kind": "raw", "text": line})
                continue
            etype = obj.get("type")
            if etype == "director_prompt":
                events.append({
                    "seq": idx, "kind": "director_prompt", "turn": obj.get("turn"),
                    "model": obj.get("model"), "timestamp": obj.get("timestamp"),
                    "prompt": obj.get("prompt", ""),
                })
            elif etype == "hfss_job_status":
                events.append({
                    "seq": idx, "kind": "hfss_job", "job_id": obj.get("job_id"),
                    "state": obj.get("state"), "timestamp": obj.get("timestamp"),
                    "detail": obj.get("detail", ""),
                })
            elif etype == "director_audit":
                events.append({
                    "seq": idx, "kind": "director_audit", "device_id": obj.get("device_id"),
                    "passed": obj.get("passed"), "timestamp": obj.get("timestamp"),
                    "summary": obj.get("summary", ""), "data": obj.get("data"),
                })
            elif etype == "thinking":
                if events and events[-1]["kind"] == "thinking" and events[-1].get("turn") == obj.get("turn"):
                    events[-1]["text"] += str(obj.get("text", ""))
                else:
                    events.append({"seq": idx, "kind": "thinking", "turn": obj.get("turn"), "text": str(obj.get("text", ""))})
            elif etype == "tool_call":
                events.append({
                    "seq": idx, "kind": "tool_call", "turn": obj.get("turn"),
                    "call_id": obj.get("callId"), "tool": obj.get("tool"),
                    "input": obj.get("input"),
                })
            elif etype == "tool_result":
                parsed_res = obj.get("result")
                if isinstance(parsed_res, str):
                    try:
                        parsed_res = json.loads(parsed_res)
                    except ValueError:
                        pass
                events.append({
                    "seq": idx, "kind": "tool_result", "turn": obj.get("turn"),
                    "call_id": obj.get("callId"), "status": obj.get("status"),
                    "result": parsed_res,
                })
            elif etype == "text":
                if events and events[-1]["kind"] == "assistant_text" and events[-1].get("turn") == obj.get("turn"):
                    events[-1]["text"] += str(obj.get("text", ""))
                else:
                    events.append({"seq": idx, "kind": "assistant_text", "turn": obj.get("turn"), "text": str(obj.get("text", ""))})
            elif etype == "final":
                events.append({
                    "seq": idx, "kind": "final", "turn": obj.get("turn"),
                    "reason": obj.get("reason"), "text": obj.get("text", ""),
                })
            elif etype == "status":
                phase = obj.get("phase")
                if phase in ("turn_start", "turn_end"):
                    events.append({"seq": idx, "kind": "status", "phase": phase, "turn": obj.get("turn"), "reason": obj.get("reason")})
    return {"session_id": session_id, "meta": meta, "events": events}


def _m4_dashboard_status():
    listed = m1_m4_tools.m4_list_devices()
    enriched = []
    for item in listed["devices"]:
        cid = item["device_id"]
        arch = m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / cid
        m1_summary = None
        if (arch / f"{cid}.aedt").is_file():
            try:
                m1 = m1_m4_tools.m1_validity_gate(device_id=cid, archive_dir=arch)
                m1_summary = {
                    "gate_verdict": m1["gate_verdict"],
                    "ready_for_acceptance": m1["ready_for_acceptance"],
                    "model_validity": m1["model_validity"]["status"],
                    "physical_consistency": m1["physical_consistency"]["status"],
                    "spec_compliance": m1["spec_compliance"]["status"],
                }
            except Exception as exc:
                m1_summary = {"gate_verdict": "ERROR", "error": str(exc)[:160]}
        images = []
        a3_dir = arch / "audit_3d"
        if a3_dir.is_dir():
            for png in sorted(a3_dir.glob("*.png")):
                images.append({"filename": png.name, "url": f"/api/m4/image/{cid}/{png.name}"})
        enriched.append(dict(item, m1=m1_summary, audit_images=images))
    cmp_file = SESSIONS_ROOT / "dsh_m4_model_compare.json"
    compare = json.loads(cmp_file.read_text(encoding="utf-8-sig")) if cmp_file.is_file() else {"models": [], "rows": []}
    return {"module": listed["module"], "excluded_array_devices": listed["excluded_array_devices"],
            "devices": enriched, "compare": compare}
MAX_INPUT = 32 * 1024
RUN_ID = r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}"
JOB_ID = r"j_[0-9a-f]{18}"
ASSET_TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".ico": "image/x-icon",
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp",
    ".woff": "font/woff", ".woff2": "font/woff2",
}


class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status = status
        self.code = code


def object_fields(value, required, optional=()):
    if not isinstance(value, dict) or not set(required) <= value.keys() <= set(required) | set(optional):
        raise ApiError(400, "INVALID_INPUT", "请求的字段不符合此操作的接口定义。")
    return value


def registered_run_id(value):
    if not isinstance(value, str) or not re.fullmatch(RUN_ID, value):
        raise ApiError(400, "INVALID_RUN_ID", "工程编号格式错误。")
    return value


def evaluate_run(data):
    object_fields(data, ("run_id",))
    run_id = registered_run_id(data["run_id"])
    # The registered report is the source of both IDs. The RF tool rechecks the solve,
    # hashes, port mapping and stored records and calculates the metrics from the S4P.
    report = json.loads(web_data.archive_file(run_id, "report").read_bytes())
    result = evaluate_sparameters(report["result_id"], report["design_id"])
    if result["status"] != "OK":
        raise ApiError(422, result["error_code"], result["message"])
    return result


def submit(data):
    object_fields(data, ("kind", "payload"), ("timeout_s",))
    kind, payload = data["kind"], data["payload"]
    if kind not in ("build", "repair", "design", "standalone", *jobs.NATIVE_DEVICE_JOBS):
        raise ApiError(400, "UNSUPPORTED_JOB", "此器件或工作流尚未接入原生 HFSS 求解。")
    if not isinstance(payload, dict):
        raise ApiError(400, "INVALID_INPUT", "payload 必须为 JSON 对象。")
    if kind in jobs.NATIVE_DEVICE_JOBS:
        object_fields(payload, ("max_repairs",))
    if "baseline_run_id" in payload:
        web_data.archive_file(registered_run_id(payload["baseline_run_id"]), "report")
    if "synthesis_run_id" in payload:
        web_data.archive_file(registered_run_id(payload["synthesis_run_id"]), "report")
    return jobs.submit_job(kind, payload, timeout_s=data.get("timeout_s", 1800))


def conversation_turn(data):
    from uuid import UUID
    from .open_dialogue import process_turn, wants_feedback
    object_fields(data, ("message", "conversation_id"), ("state", "job_id"))
    try:
        conversation_id = UUID(data["conversation_id"]).hex
    except (ValueError, TypeError, AttributeError):
        raise ApiError(400, "INVALID_CONVERSATION", "对话编号需要使用 UUID。") from None
    job_id = data.get("job_id")
    if job_id is not None and (not isinstance(job_id, str) or not re.fullmatch(JOB_ID, job_id)):
        raise ApiError(400, "INVALID_JOB_ID", "作业编号格式错误。")
    feedback = (capabilities._dialogue_feedback(capabilities.ToolPolicy(), job_id, data["message"])
                if job_id is not None and wants_feedback(data["message"]) else None)
    result = process_turn(data["message"], data.get("state"), feedback=feedback)
    action = result.pop("action", None)
    if not action:
        return result
    # Key the native queue receipt to this conversation and the actual compiled design.
    # Replaying a lost response or asking again for the same solve reuses the job.
    payload = action["payload"]
    fingerprint = json.dumps([conversation_id, action["kind"], payload], sort_keys=True, allow_nan=False)
    request_id = "chat_" + hashlib.sha256(fingerprint.encode()).hexdigest()[:40]
    job = jobs.submit_job(action["kind"], payload, request_id=request_id)
    result.update(stage="submitted", job={"id": job["id"], "state": job["state"]},
                  reply=f"已登记 HFSS 作业 {job['id']}。初始求解 1 次，最多允许 {payload['max_repairs']} 次修正。")
    return result


def json_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 对象含有重复字段。")
    return obj


class LocalServer(ThreadingHTTPServer):
    allow_reuse_address = False

    def __init__(self, port=DEFAULT_PORT):
        self.csrf_token = secrets.token_urlsafe(32)
        super().__init__(("127.0.0.1", port), RequestHandler)
        self.url = f"http://127.0.0.1:{self.server_port}/"
        port_suffix = "" if self.server_port == 80 else f":{self.server_port}"
        self.hosts = {"127.0.0.1" + port_suffix, "localhost" + port_suffix}

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class RequestHandler(BaseHTTPRequestHandler):
    server_version = "RF-Agent"

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; "
                         "style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; "
                         "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        super().end_headers()

    def send_error(self, code, message=None, explain=None):
        self.json_response(code, {"error": {"code": "HTTP_ERROR", "message": message or "HTTP error"}})

    def json_response(self, status, data):
        body = json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def send_file(self, path, content_type, *, attachment=False):
        with path.open("rb") as stream:
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(path.stat().st_size))
            if attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
            self.end_headers()
            if self.command != "HEAD":
                shutil.copyfileobj(stream, self.wfile)

    def check_origin(self):
        hosts = self.headers.get_all("Host", [])
        if len(hosts) != 1 or hosts[0].lower() not in self.server.hosts:
            raise ApiError(403, "INVALID_HOST", "请从本机 RF-Agent 工作台地址访问。")
        origins = self.headers.get_all("Origin", [])
        same_origin = origins == ["http://" + hosts[0].lower()]
        if (origins and not same_origin) or self.headers.get("Sec-Fetch-Site") == "cross-site":
            raise ApiError(403, "INVALID_ORIGIN", "请求来源与本机工作台不符。")
        if self.command == "POST":
            tokens = self.headers.get_all("X-RF-CSRF", [])
            if not same_origin or len(tokens) != 1 or not tokens[0].isascii() or not secrets.compare_digest(
                    tokens[0], self.server.csrf_token):
                raise ApiError(403, "CSRF_REJECTED", "请从工作台重新载入页面后提交操作。")

    def read_request(self):
        if self.headers.get_content_type() != "application/json":
            raise ApiError(415, "CONTENT_TYPE", "请求需要使用 application/json。")
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not re.fullmatch(r"[0-9]{1,10}", lengths[0]):
            raise ApiError(400, "INVALID_LENGTH", "需要有效的 Content-Length。")
        size = int(lengths[0])
        if size > MAX_INPUT:
            raise ApiError(413, "BODY_TOO_LARGE", "请求超过 32 KiB。")
        try:
            body = self.rfile.read(size)
            if len(body) != size:
                raise ValueError("incomplete request body")
            value = json.loads(body.decode("utf-8"), object_pairs_hook=json_object)
            json.dumps(value, allow_nan=False)
        except (ValueError, RecursionError) as exc:
            raise ApiError(400, "INVALID_JSON", "请求需要使用有效的 UTF-8 JSON。") from exc
        return value

    def get(self, path):
        if path == "/api/identity":
            return self.json_response(200, IDENTITY)
        if path == "/api/bootstrap":
            return self.json_response(200, dict(web_data.bootstrap(), csrf_token=self.server.csrf_token,
                                                standalone_design=True, multi_device=True,
                                                device_api_version=DEVICE_API_VERSION))
        if path == "/api/devices":
            return self.json_response(200, capabilities.invoke("rf_list_devices", {}))
        if path == "/api/dsh/sessions":
            return self.json_response(200, {"sessions": _list_dsh_sessions()})
        match = re.fullmatch(rf"/api/dsh/sessions/({SESSION_ID_RE})", path)
        if match:
            return self.json_response(200, _read_dsh_session(match[1]))
        if path == "/api/m4/status":
            return self.json_response(200, _m4_dashboard_status())
        match = re.fullmatch(r"/api/m4/image/([A-Za-z0-9_]+)/([A-Za-z0-9_.-]+\.png)", path)
        if match:
            cid, fname = match.groups()
            if cid not in m1_m4_tools.M4_NON_ARRAY_DEVICES:
                raise ApiError(404, "NOT_FOUND", "器件不存在。")
            img = (m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / cid / "audit_3d" / fname).resolve()
            if not img.is_file() or img.parent != (m1_m4_tools.DEFAULT_M4_ARCHIVE_ROOT / cid / "audit_3d").resolve():
                raise FileNotFoundError(fname)
            return self.send_file(img, "image/png")
        if path == "/api/jobs":
            return self.json_response(200, {"jobs": jobs.list_jobs()})
        match = re.fullmatch(rf"/api/jobs/({JOB_ID})", path)
        if match:
            record = jobs.get_job(match[1])
            if record is None:
                raise ApiError(404, "JOB_NOT_FOUND", "作业编号不存在。")
            if record["kind"] in ("build", "design", "repair", "standalone", *jobs.NATIVE_DEVICE_JOBS) and record["state"] == "completed":
                verified = capabilities.invoke("rf_job_status", {"job_id": match[1]})
                record = dict(record, run_id=verified["run_id"], device=verified.get("device", "branchline"),
                              all_constraints_passed=verified.get("all_constraints_passed"),
                              delivery_passed=verified.get("delivery_passed"))
            return self.json_response(200, record)
        device_jobs = "|".join(jobs.NATIVE_DEVICE_JOBS)
        match = re.fullmatch(rf"/api/devices/({device_jobs})/runs/({RUN_ID})(?:/files/(model|touchstone|acceptance))?", path)
        if match:
            device, run_id, key = match.groups()
            archive = device_families.native_module(device).ARCHIVE
            result = capabilities.invoke("rf_get_run", {"run_id": run_id, "device": device})
            if not key:
                return self.json_response(200, result)
            if key not in result["artifacts"]:
                raise FileNotFoundError(key)
            folder = (archive / run_id).resolve()
            source = Path(result["artifacts"][key]["path"]).resolve()
            if folder.parent != archive.resolve() or source.parent != folder:
                raise ApiError(422, "INVALID_ARCHIVE", "文件与已登记的原生工程目录不一致。")
            return self.send_file(source, "application/octet-stream", attachment=True)
        match = re.fullmatch(rf"/api/runs/({RUN_ID})", path)
        if match:
            return self.json_response(200, web_data.run_detail(match[1]))
        match = re.fullmatch(rf"/api/runs/({RUN_ID})/files/(model|touchstone|report)", path)
        if match:
            source = web_data.archive_file(match[1], match[2])
            mime = "application/json" if match[2] == "report" else "application/octet-stream"
            return self.send_file(source, mime, attachment=True)
        if path.startswith("/api/"):
            raise ApiError(404, "NOT_FOUND", "此接口或资源不存在。")
        name = "index.html" if path == "/" else path.removeprefix("/")
        if not re.fullmatch(r"[A-Za-z0-9_./-]+", name) or any(
                p in ("", ".", "..") or p.startswith(".") for p in name.split("/")):
            raise ApiError(404, "NOT_FOUND", "页面资源不存在。")
        target = (WEB / name).resolve()
        if target.suffix.lower() not in ASSET_TYPES or not target.is_relative_to(WEB) or not target.is_file():
            raise ApiError(404, "NOT_FOUND", "页面资源不存在。")
        self.send_file(target, ASSET_TYPES[target.suffix.lower()])

    def post(self, path):
        data = self.read_request()
        if path == "/api/conversation":
            result = conversation_turn(data)
            return self.json_response(202 if result["stage"] == "submitted" else 200, result)
        if path == "/api/size":
            return self.json_response(200, capabilities.invoke("rf_size_device", data))
        if path == "/api/evaluate":
            return self.json_response(200, evaluate_run(data))
        if path == "/api/knowledge":
            object_fields(data, ("query",), ("layer", "status", "limit", "kind", "topic"))
            return self.json_response(200, knowledge.query_cards(**data))
        if path == "/api/jobs":
            return self.json_response(202, submit(data))
        raise ApiError(404, "NOT_FOUND", "此接口不存在。")

    def handle_request(self):
        try:
            self.check_origin()
            path = self.path.partition("?")[0]
            if self.command == "POST":
                self.post(path)
            else:
                self.get(path)
        except (ConnectionResetError, BrokenPipeError):
            return
        except ApiError as exc:
            self.json_response(exc.status, {"error": {"code": exc.code, "message": str(exc)}})
        except FileNotFoundError:
            self.json_response(404, {"error": {"code": "NOT_FOUND", "message": "请求的归档或文件不存在。"}})
        except ValueError as exc:
            code = getattr(exc, "code", "INVALID_INPUT")
            status = 404 if code == "UNKNOWN_SIMULATION_ID" else (422 if code != "INVALID_INPUT" else 400)
            self.json_response(status, {"error": {"code": code, "message": str(exc)}})
        except sqlite3.OperationalError as exc:
            self.json_response(503, {"error": {"code": "DATABASE_UNAVAILABLE", "message": str(exc)}})
        except Exception:
            logging.exception("RF request failed")
            self.json_response(500, {"error": {"code": "INTERNAL_ERROR", "message": "读取或执行失败，请查看本地服务日志。"}})

    do_GET = do_HEAD = do_POST = handle_request


def _local_json(port, path):
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        if response.status == 200 and response.headers.get_content_type() == "application/json":
            return json.loads(response.read(1024 * 1024))
    except (OSError, HTTPException, ValueError):
        pass
    finally:
        conn.close()


def same_workbench(port):
    return _local_json(port, "/api/identity") == IDENTITY


def _current_ui(port):
    return same_workbench(port) and (_local_json(port, "/api/bootstrap") or {}).get("device_api_version") == DEVICE_API_VERSION


def _desktop_url(port):
    # An older server can belong to this project and still lack the device API.
    # Check identity before falling back so a different project on a requested port is never opened.
    candidates = [port]
    if same_workbench(port) and not _current_ui(port):
        candidates += list(range(port + 1, min(port + 17, 65536)))
    available = []
    for candidate in candidates:
        try:
            with LocalServer(candidate):
                available.append(candidate)
        except OSError:
            if _current_ui(candidate):
                return f"http://127.0.0.1:{candidate}/"
    for candidate in available:
        proc = subprocess.Popen([sys.executable, "-B", "-m", "rf_agent.web_server", "--port", str(candidate)],
                                cwd=WEB.parent.parent, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                start_new_session=sys.platform != "win32")
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if _current_ui(candidate):
                return f"http://127.0.0.1:{candidate}/"
            if proc.poll() is not None:
                break
            time.sleep(.15)
    raise OSError("请求的端口已被占用或工作台未能启动")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--open", action="store_true", help="open the local UI in your default browser")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    if args.open:
        try:
            url = _desktop_url(args.port)
        except OSError as exc:
            parser.exit(1, f"Unable to open RF-Agent on 127.0.0.1:{args.port}: {exc}\n")
        print(f"RF-Agent   {url}", flush=True)
        webbrowser.open(url)
        return 0
    try:
        server = LocalServer(args.port)
    except OSError as exc:
        parser.exit(1, f"Unable to start RF-Agent on 127.0.0.1:{args.port}: {exc}\n")
    with server:
        print(f"RF-Agent   {server.url}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
