from __future__ import annotations

import copy
import json
import math
import os
import re
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from tools.agent import design, design_spec, llm, contracts
from tools.design_preview import preview
from tools.manufacturing import dfm
from tools.studio.processes import SOLVER_SLOT, run_process
from tools.agent.team_runtime import Cancelled

ROOT = Path(__file__).resolve().parents[2]
TASK = json.loads((ROOT / "benchmarks/tasks/divider_3p5_wilkinson.json").read_text(encoding="utf-8"))


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


class Studio:
    timestamp = staticmethod(now)

    def __init__(self, root=None):
        self.root = Path(root or ROOT / "runs/studio").resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.config = {"base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                       "model": os.environ.get("RFDB_LLM_MODEL", ""),
                       "api_key": os.environ.get("OPENAI_API_KEY", "")}
        # Work interrupted by a server shutdown must never remain RUNNING forever.
        for path in self.root.glob("*/session.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                for job in data.get("jobs", []):
                    if job["status"] in {"QUEUED", "RUNNING", "CANCELLING"}:
                        job.update(status="INTERRUPTED", error="服务已重启，请检查已保存产物后重新运行")
                data["busy"] = False
                self.save(data)
            except (ValueError, OSError, KeyError):
                continue

    def safe_error(self, exc):
        text = str(exc)
        key = self.config.get("api_key")
        return text.replace(key, "[REDACTED]") if key else text

    def configure(self, value):
        with self.lock:
            candidate = dict(self.config)
            for key in ("base_url", "model", "api_key"):
                if key in value and (key != "api_key" or value[key]):
                    candidate[key] = str(value[key]).strip()
            if not re.match(r"^https?://[^/]+", candidate["base_url"]):
                raise ValueError("API 地址须为 http(s) URL")
            self.config = candidate
            return self.public_config()

    def public_config(self):
        return {"base_url": self.config["base_url"], "model": self.config["model"],
                "has_key": bool(self.config["api_key"]),
                "ready": bool(self.config["api_key"] and self.config["model"])}

    def path(self, sid):
        if not re.fullmatch(r"[a-f0-9]{32}", sid):
            raise ValueError("无效会话 ID")
        return self.root / sid

    def load(self, sid):
        with self.lock:
            return json.loads((self.path(sid) / "session.json").read_text(encoding="utf-8"))

    def save(self, data):
        plan = data["plan"]
        current_hash = design_spec.sha256_json(data["params"])
        if ((plan.get("review") or {}).get("approved") is False
                or (plan.get("parameter_hash") and plan["parameter_hash"] != current_hash)):
            data["legacy_plan"] = plan
            data["plan"] = self.parameter_plan(data, "MIGRATED_PARAMETERS")
        data.setdefault("task_spec", contracts.task_spec(TASK))
        data.setdefault("task_binding", {"status": "BOUND", "tool_task": contracts.task_spec(TASK),
                                        "task_hash": design_spec.sha256_json(contracts.task_spec(TASK))})
        data.setdefault("llm_usage", {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
        data["plan"].setdefault("revision", data["revision"])
        data["plan"].setdefault("parameter_hash", design_spec.sha256_json(data["params"]))
        with self.lock:
            dump(self.path(data["id"]) / "session.json", data)
            self.save_concept(data)

    def save_concept(self, data):
        folder = self.path(data["id"]) / "concepts" / f"r{data['revision']:04d}"
        if (folder / "manifest.json").exists():
            return
        folder.mkdir(parents=True, exist_ok=True)
        layout = design.derive_layout(data["params"])
        spec = design_spec.build_spec(data["params"], revision=data["revision"], task=TASK)
        dump(folder / "design_spec.json", spec)
        renders = {"layout.svg": preview._layout_svg(layout, title=f"r{data['revision']} · 参数化结构图 · 未验证CAD"),
                   "circuit.svg": preview._topology_svg(layout),
                   "stackup.svg": preview._stackup_svg({"dielectric_height_mm": 0.762}),
                   "isometric.svg": preview._iso_svg(layout)}
        for name, content in renders.items():
            (folder / name).write_text(content, encoding="utf-8")
        # Millimetre mesh at physical layer heights, unlike the exaggerated UI view.
        lines = ["# RF Studio parametric concept mesh; units: mm; not solver CAD", "mtllib model.mtl"]
        vertex = 1

        def box(name, rect, z0, z1, material):
            nonlocal vertex
            x0, y0, x1, y1 = (rect[k] for k in ("x0", "y0", "x1", "y1"))
            lines.extend([f"o {name}", f"usemtl {material}"])
            lines.extend(f"v {x} {y} {z}" for x, y, z in (
                (x0,y0,z0),(x1,y0,z0),(x1,y1,z0),(x0,y1,z0),
                (x0,y0,z1),(x1,y0,z1),(x1,y1,z1),(x0,y1,z1)))
            for face in ((0,3,2,1),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7),(4,5,6,7)):
                lines.append("f " + " ".join(str(vertex+i) for i in face))
            vertex += 8

        box("Ground", layout["board"], -.035, 0, "copper")
        box("Substrate", layout["board"], 0, .762, "substrate")
        for trace in layout["traces"]:
            box(trace["name"], trace, .762, .797, "copper")
        box("ResistorConcept", layout["resistor"], .797, 1.247, "resistor")
        (folder / "model.obj").write_text("\n".join(lines), encoding="utf-8")
        (folder / "model.mtl").write_text("newmtl copper\nKd 0.75 0.55 0.29\nnewmtl substrate\nKd 0.3 0.55 0.43\nnewmtl resistor\nKd 0.75 0.76 0.7\n", encoding="utf-8")
        import hashlib
        dump(folder / "manifest.json", {"source": "PARAMETRIC_CONCEPT", "revision": data["revision"],
             "parameter_hash": spec["parameter_hash"], "units": "mm", "cad_verified": False,
             "note": "矩形参数网格，导体存在重叠；非求解器CAD、非制造文件。阻焊未建模。",
             "files": [{"name": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
                       for p in sorted(folder.iterdir()) if p.is_file()]})

    def sessions(self):
        rows = []
        with self.lock:
            for path in self.root.glob("*/session.json"):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    rows.append({k: data[k] for k in ("id", "title", "updated", "revision", "busy")})
                except (OSError, ValueError, KeyError):
                    continue
        return sorted(rows, key=lambda row: row["updated"], reverse=True)

    def create(self):
        with self.lock:
            data = {"id": uuid.uuid4().hex, "title": "Wilkinson 设计探索", "created": now(),
                    "updated": now(), "revision": 1, "params": design.default_params(), "busy": False,
                    "messages": [{"role": "assistant", "content": "这里是你的射频设计工作台。当前载入项目的 3.5 GHz Wilkinson 初始方案，尚未调用模型或运行仿真。你可以描述设计想法、调整参数，或配置自己的 API 后开始多智能体讨论。", "time": now()}],
                    "plan": {"source": "PROJECT_TEMPLATE", "summary": "3.5 GHz 等分 Wilkinson 微带功分器",
                             "steps": ["50 Ω 输入与输出，双臂目标阻抗 70.7 Ω", "RO4350B 介质 0.762 mm，铜厚 35 µm", "100 Ω 隔离电阻；先检查几何与工艺，再运行 ADS/HFSS"]},
                    "events": [], "jobs": [], "simulation_eligible": True}
            self.save(data)
            return self.view(data["id"])

    def view(self, sid):
        with self.lock:
            data = self.load(sid)
        data["layout"] = design.derive_layout(data["params"])
        data["spec"] = design_spec.build_spec(data["params"], revision=data["revision"], task=TASK)
        data["dfm"] = dfm.check_design(design.dfm_design(data["params"]))
        data["task"] = TASK
        data["config"] = self.public_config()
        return data

    def update_params(self, sid, patch):
        with self.lock:
            data = self.load(sid)
            if data["busy"]:
                raise ValueError("当前会话正在运行，请完成后再修改参数")
            if not isinstance(patch, dict) or any(type(v) not in (int, float) for v in patch.values()):
                raise ValueError("参数修改必须是数值对象，不能使用布尔值或字符串")
            params = design.apply_patch(data["params"], patch)
            if params != data["params"]:
                data["params"] = params
                data["revision"] += 1
                data["plan"] = self.parameter_plan(data, "MANUAL_PARAMETERS")
                data["updated"] = now()
                data["events"].append({"role": "user", "status": "UPDATED", "time": now(),
                                       "detail": "手动更新参数，既有仿真结果保留在原版本下"})
                self.save(data)
        return self.view(sid)

    def event(self, sid, role, status, detail):
        with self.lock:
            data = self.load(sid)
            data["events"].append({"role": role, "status": status, "detail": detail, "time": now()})
            data["updated"] = now()
            self.save(data)

    def reserve(self, sid, kind):
        with self.lock:
            data = self.load(sid)
            if data["busy"]:
                raise ValueError("当前会话已有任务在运行")
            if not self.public_config()["ready"]:
                raise ValueError("请先配置 API 地址、密钥及模型名称")
            jid = uuid.uuid4().hex
            data["busy"] = True
            data["jobs"].append({"id": jid, "kind": kind, "status": "QUEUED", "revision": data["revision"],
                                 "parameter_hash": design_spec.sha256_json(data["params"]),
                                 "task_hash": design_spec.sha256_json(data["task_spec"]), "time": now(), "cancel_requested": False})
            self.save(data)
            return jid, copy.deepcopy(self.config), data

    def finish(self, sid, jid, status, **extra):
        with self.lock:
            data = self.load(sid)
            next(j for j in data["jobs"] if j["id"] == jid).update(status=status, **extra)
            data["busy"] = False
            data["updated"] = now()
            self.save(data)

    def parameter_plan(self, data, source):
        return {"source": source, "summary": f"Wilkinson 参数版本 r{data['revision']}",
                "steps": ["当前几何来自已保存参数；此前的推理方案保留在历史调用中。",
                          "性能结论必须引用同一参数版本的真实仿真结果。"],
                "revision": data["revision"], "parameter_hash": design_spec.sha256_json(data["params"])}

    def is_cancelled(self, sid, jid):
        with self.lock:
            job = next(j for j in self.load(sid)["jobs"] if j["id"] == jid)
            return bool(job.get("cancel_requested") or job["status"] in {"CANCELLED", "INTERRUPTED"})

    def cancel(self, sid):
        with self.lock:
            data = self.load(sid)
            if not data["busy"]:
                raise ValueError("没有可取消的运行任务")
            job = next(j for j in reversed(data["jobs"]) if j["status"] in {"QUEUED", "RUNNING", "CANCELLING"})
            job.update(cancel_requested=True, status="CANCELLING")
            self.save(data)
            return {"job_id": job["id"], "status": "CANCELLING"}

    def checkpoint(self, sid, jid, record, usage):
        with self.lock:
            data = self.load(sid)
            job = next(j for j in data["jobs"] if j["id"] == jid)
            job.setdefault("call_records", {})
            # A call has two durable writes (before/after); allocate its stable index once.
            key = str(record["call_index"])
            if key not in job["call_records"]:
                job["call_records"][key] = len(job["call_records"]) + 1
                data["llm_usage"]["calls"] += 1
            index = job["call_records"][key]
            dump(self.path(sid) / "calls" / jid / f"{index:02d}_{record['role']}.json", record)
            previous = job.get("usage") or {}
            for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                data["llm_usage"][name] += usage.get(name, 0) - previous.get(name, 0)
            job["usage"] = dict(usage)
            job["checkpoint"] = {"role": record["role"], "attempt": record["attempt"], "call": index,
                                 "status": record["status"], "contract_version": contracts.VERSION}
            if not job.get("cancel_requested"):
                job["status"] = "RUNNING"
            self.save(data)

    def start_chat(self, sid, message, background=True):
        if not isinstance(message, str) or not message.strip() or len(message) > 12000:
            raise ValueError("请输入 1–12000 字符的消息")
        jid, config, data = self.reserve(sid, "chat")
        with self.lock:
            data = self.load(sid)
            data["messages"].append({"role": "user", "content": message.strip(), "time": now()})
            data["title"] = message.strip()[:32]
            self.save(data)
        if background:
            threading.Thread(target=self.chat, args=(sid, jid, config), daemon=True).start()
        else:
            self.chat(sid, jid, config)
        return {"job_id": jid}

    def chat(self, sid, jid, config):
        from tools.studio.team_chat import chat
        chat(self, sid, jid, config, TASK)

    def start_run(self, sid, options, background=True):
        ads = options.get("ads_rounds", 3)
        hfss = options.get("with_hfss", False)
        if type(ads) is not int or not 1 <= ads <= 10 or type(hfss) is not bool:
            raise ValueError("ADS 预算须为1–10整数，with_hfss须为布尔值")
        if hfss and ads < 2:
            raise ValueError("HFSS 流程至少需要2轮 ADS 预算")
        if type(options.get("acknowledge_dfm", False)) is not bool:
            raise ValueError("工艺确认须为布尔值")
        if options.get("runtime", "dual_loop") not in {"dual_loop", "legacy"}:
            raise ValueError("未知运行时")
        with self.lock:
            current = self.load(sid)
            expected = contracts.task_spec(TASK)
            bound = current.get("task_binding") or {}
            if (not current.get("simulation_eligible", True) or bound.get("status") != "BOUND"
                    or current.get("task_spec") != expected
                    or bound.get("task_hash") != design_spec.sha256_json(expected)):
                raise ValueError("当前讨论超出已接入建模范围，请先新建 Wilkinson 任务或讨论已支持任务")
            if "task_hash" in options and options["task_hash"] != bound["task_hash"]:
                raise ValueError("界面任务绑定已变化，请刷新后重试")
            jid, config, data = self.reserve(sid, "simulation")
        args = (sid, jid, config, data, {**options, "ads_rounds": ads, "with_hfss": hfss})
        if background:
            threading.Thread(target=self.run, args=args, daemon=True).start()
        else:
            self.run(*args)
        return {"job_id": jid}

    def run(self, sid, jid, config, snapshot, options):
        acquired = False
        try:
            self.event(sid, "simulation", "QUEUED", "等待本地仿真资源")
            while not acquired:
                if self.is_cancelled(sid, jid):
                    raise Cancelled("排队中的仿真任务已取消")
                acquired = SOLVER_SLOT.acquire(timeout=0.2)
            with self.lock:
                data = self.load(sid)
                job = next(j for j in data["jobs"] if j["id"] == jid)
                if job.get("cancel_requested"):
                    raise Cancelled("任务已取消")
                job["status"] = "RUNNING"
                self.save(data)
            jobdir = self.path(sid) / "simulations" / jid
            jobdir.mkdir(parents=True)
            seed = jobdir / "parameters.json"
            dump(seed, snapshot["params"])
            runtime = options.get("runtime", "dual_loop")
            command = [sys.executable, "-m", "tools.agent.run_wilkinson_loop", "--runtime", runtime,
                       "--policy", "deterministic" if runtime == "dual_loop" else "multi_agent",
                       "--llm-provider", "openai", "--auto-approve", "--parameters-json", str(seed),
                       "--max-ads-rounds", str(options["ads_rounds"]), "--output-dir", str(jobdir / "run")]
            if options["with_hfss"]:
                command += ["--with-hfss", "--max-hfss-rounds", "2"]
            if options.get("acknowledge_dfm"):
                command += ["--acknowledge-dfm"]
            environment = {**os.environ, "OPENAI_API_KEY": config["api_key"],
                           "OPENAI_BASE_URL": config["base_url"], "RFDB_LLM_MODEL": config["model"],
                           "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
            self.event(sid, "simulation", "RUNNING", f"r{snapshot['revision']} · ADS预算{options['ads_rounds']} · HFSS={options['with_hfss']}")
            with (jobdir / "console.log").open("w", encoding="utf-8") as output:
                result = run_process(command, cwd=ROOT, env=environment, stdout=output,
                                     cancelled=lambda: self.is_cancelled(sid, jid), timeout=7200)
            verdict_path = jobdir / "run/verdict.json"
            verdict = json.loads(verdict_path.read_text(encoding="utf-8")) if verdict_path.exists() else None
            with self.lock:
                current = self.load(sid)
                if self.is_cancelled(sid, jid):
                    raise Cancelled("仿真任务已取消，未应用结果")
                if verdict and current["revision"] == snapshot["revision"]:
                    params = verdict.get("parameters")
                    if params:
                        design.validate_params(params)
                        if params != current["params"]:
                            current["params"] = params
                            current["revision"] += 1
                            current["plan"] = self.parameter_plan(current, "SIMULATION_RESULT")
                        self.save(current)
            status = verdict.get("status", "FAILED") if verdict else "FAILED"
            self.event(sid, "simulation", status, verdict.get("reason", "") if verdict else "求解器未产生判定，请查看运行日志")
            self.finish(sid, jid, "DONE" if result.returncode == 0 else "FAILED", verdict=verdict,
                        returncode=result.returncode, result_status=status)
        except Exception as exc:
            status = "CANCELLED" if isinstance(exc, Cancelled) else "FAILED"
            self.event(sid, "simulation", status, self.safe_error(exc))
            self.finish(sid, jid, status, error=self.safe_error(exc))
        finally:
            if acquired:
                SOLVER_SLOT.release()

    def svg(self, sid, kind):
        data = self.view(sid)
        layout = data["layout"]
        renderers = {"layout": lambda: preview._layout_svg(layout, title=f"r{data['revision']} · 参数化结构图 · 未验证CAD"),
                     "circuit": lambda: preview._topology_svg(layout),
                     "stackup": lambda: preview._stackup_svg({"dielectric_height_mm": 0.762}),
                     "iso": lambda: preview._iso_svg(layout)}
        if kind not in renderers:
            raise ValueError("未知图示类型")
        return renderers[kind]()

    def artifacts(self, sid):
        folder = self.path(sid)
        rows = []
        for path in folder.rglob("*"):
            if not path.is_file() or path.suffix == ".tmp":
                continue
            relative = path.relative_to(folder).as_posix()
            if path.resolve().is_relative_to(folder):
                rows.append({"path": relative, "size": path.stat().st_size,
                             "kind": "model" if path.suffix.lower() in {".aedt", ".step", ".stp", ".stl", ".obj"} else
                             "image" if path.suffix.lower() in {".png", ".svg", ".jpg"} else
                             "sparameters" if re.search(r"\.s\d+p$", path.name, re.I) else "file"})
        return sorted(rows, key=lambda row: row["path"])

    def artifact_path(self, sid, relative):
        folder = self.path(sid)
        path = (folder / relative).resolve()
        if not path.is_relative_to(folder) or not path.is_file():
            raise ValueError("文件不存在或路径越界")
        return path

    def curves(self, sid, relative):
        path = self.artifact_path(sid, relative)
        if not re.search(r"\.s\d+p$", path.name, re.I):
            raise ValueError("请选择真实 Touchstone 文件")
        sys.path.insert(0, str(ROOT / "src")) if str(ROOT / "src") not in sys.path else None
        from emdesignarena.touchstone import read_touchstone
        dataset = read_touchstone(str(path))
        samples = dataset.points
        n = len(samples[0].s)
        series = []
        for i, j in ((0, 0), (1, 0), (2, 0), (1, 2)):
            if max(i, j) < n:
                series.append({"label": f"S{i+1}{j+1}", "points": [
                    [p.freq_ghz, max(-100, 20 * math.log10(max(abs(p.s[i][j]), 1e-15)))] for p in samples]})
        return {"source": relative, "series": series}
