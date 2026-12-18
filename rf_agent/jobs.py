"""Persistent single-worker queue for branchline HFSS and RF design jobs on Windows."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import time
from typing import Any
from uuid import uuid4

from . import builder

BASE = builder.ROOT / "runs" / "rf_jobs"
FAILURES = ("failed", "timed_out", "interrupted")
NATIVE_DEVICE_JOBS = ("wilkinson", "rat_race", "wilkinson_1to4", "quarter_wave_transformer")


def _worker_python() -> str:
    """Return the PyAEDT-capable Python interpreter for queued HFSS worker processes."""
    for env_key in ("RF_BACKEND_PYTHON", "RFDESIGNBENCH_HFSS_PYTHON"):
        cand = str(os.environ.get(env_key, "") or "").strip()
        if cand and Path(cand).is_file():
            return cand
    bundled = Path.home() / "aris-mcp" / "pyaedt-mcp-venv" / "python.exe"
    if bundled.is_file():
        return str(bundled)
    return sys.executable


def _now():
    return datetime.now(timezone.utc).isoformat()


def _current_agent_version() -> str:
    ver_file = builder.ROOT / "rf_agent" / "VERSION"
    if ver_file.is_file():
        txt = ver_file.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return "unknown"


@contextmanager
def _db(base):
    base.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(base / "jobs.sqlite3", timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT NOT NULL, timeout_s INTEGER NOT NULL,
                state TEXT NOT NULL, submitted TEXT NOT NULL, started TEXT, finished TEXT,
                previous_job TEXT, exit_code INTEGER, message TEXT, result_sha256 TEXT, agent_version TEXT)""")
            cols = {r[1] for r in conn.execute("PRAGMA table_info(jobs)").fetchall()}
            if "agent_version" not in cols:
                conn.execute("ALTER TABLE jobs ADD COLUMN agent_version TEXT")
            yield conn
    finally:
        conn.close()


def _validate(kind, payload, timeout_s):
    limits = {"build": {"ir"}, "repair": {"baseline_run_id", "max_repairs", "controlled_fault", "calibrated"},
              "standalone": {"ir", "baseline_run_id", "synthesis_run_id", "calibration_run_ids", "max_repairs"},
              **dict.fromkeys(NATIVE_DEVICE_JOBS, {"ir", "baseline_run_id", "max_repairs"}),
              "m4_reproduce": {"device_id", "archive_scope", "force_resolve"},
              "field_export": {"run_id", "archive_dir", "quantity", "solution", "frequency_ghz", "points_mm", "excitation", "component"},
              "m4_audit_3d": {"device_id", "archive_scope", "archive_dir", "output_dir", "blind_sandbox_env"},
              "m4_trial": {"device_id", "base_archive_dir", "trial_name", "parameter_overrides", "archive_scope", "blind_sandbox_env", "structural_change", "change_rationale"},
              "a_short_match": {"stub_length_mm"},
              "planar_candidate": {"candidate", "rules", "case_id"},
              "model_audit": {"baseline_run_id"},
              "design": {"task", "baseline_run_id", "max_repairs", "knowledge"},
              "bench": {"baseline_run_id", "experiment_id", "paired_pso", "cma_es"}}
    if kind not in limits or not isinstance(payload, dict) or payload.keys() - limits[kind]:
        raise ValueError("Unsupported job kind or arguments")
    # WaitForSingleObject accepts a DWORD in milliseconds; 0xffffffff means infinite.
    if type(timeout_s) is not int or not 1 <= timeout_s <= 4_294_967:
        raise ValueError("Job timeout must be a positive whole second within the Windows wait range")
    if kind == "standalone" and len({"ir", "baseline_run_id", "synthesis_run_id"} & payload.keys()) > 1:
        raise ValueError("Choose one design starting point")
    if kind in NATIVE_DEVICE_JOBS and {"ir", "baseline_run_id"} <= payload.keys():
        raise ValueError("Choose a native archive or new geometry")
    if "calibration_run_ids" in payload:
        ids = payload["calibration_run_ids"]
        if ({"ir", "baseline_run_id"} & payload.keys() or not isinstance(ids, list) or not 1 <= len(ids) <= 64
                or any(not isinstance(i, str) or not builder.SAFE_NAME.fullmatch(i) for i in ids)
                or len(set(ids)) != len(ids) or payload.get("synthesis_run_id", ids[0]) not in ids):
            raise ValueError("Calibration requires explicit distinct archive IDs including the synthesis reference")
    if "synthesis_run_id" in payload and not (
            isinstance(payload["synthesis_run_id"], str) and builder.SAFE_NAME.fullmatch(payload["synthesis_run_id"])):
        raise ValueError("Invalid synthesis reference run ID")
    if kind in NATIVE_DEVICE_JOBS and "ir" in payload:
        from .device_families import native_module
        native_module(kind).validate_ir(payload["ir"])
    elif kind == "build" or "ir" in payload:
        builder.validate_ir(payload.get("ir", builder.baseline_ir()))
    if "baseline_run_id" in payload or kind in ("repair", "bench", "model_audit"):
        baseline = payload.get("baseline_run_id")
        if not isinstance(baseline, str) or not builder.SAFE_NAME.fullmatch(baseline):
            raise ValueError("Expected an archived baseline run ID")
    if "experiment_id" in payload:
        experiment = payload["experiment_id"]
        if (not isinstance(experiment, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,23}", experiment)
                or re.fullmatch(r"CON|AUX|PRN|NUL|(?:COM|LPT)[1-9]", experiment, re.IGNORECASE)):
            raise ValueError("Expected an ASCII experiment ID starting with a letter (up to 24 characters)")
    if kind == "design" and (not isinstance(payload.get("task"), str) or not payload["task"].strip()):
        raise ValueError("Provide a non-empty design task")
    if "max_repairs" in payload and (type(payload["max_repairs"]) is not int or payload["max_repairs"] < 0):
        raise ValueError("Repair budget must be a nonnegative integer")
    if kind == "design":
        from .device_families import check_native_task
        check_native_task("branchline", payload["task"], max_repairs=payload.get("max_repairs", 1))
    if kind in ("m4_reproduce", "m4_audit_3d", "m4_trial"):
        from .m1_m4_tools import M4_NON_ARRAY_DEVICES, validate_archive_dir_in_runs, validate_m4_trial_params
        if payload.get("device_id") not in M4_NON_ARRAY_DEVICES:
            raise ValueError("Unsupported M4 non-array device_id")
        if "archive_scope" in payload and payload["archive_scope"] is not None:
            sc = payload["archive_scope"]
            if not isinstance(sc, str) or not builder.SAFE_NAME.fullmatch(sc):
                raise ValueError("Invalid M4 archive_scope")
        if "archive_dir" in payload and payload["archive_dir"] is not None:
            validate_archive_dir_in_runs(payload["archive_dir"])
        if "output_dir" in payload and payload["output_dir"] is not None:
            validate_archive_dir_in_runs(payload["output_dir"])
        if "blind_sandbox_env" in payload and payload["blind_sandbox_env"] is not None:
            env_cfg = payload["blind_sandbox_env"]
            allowed_env = {
                "RF_BLIND_SANDBOX",
                "RF_BLIND_CASE_ROOT",
                "RF_BLIND_TRIAL_ROOT",
                "RF_AUTO_PRUNE_AEDTRESULTS",
                "RF_SOLVER_WORK_DIR",
            }
            if (
                not isinstance(env_cfg, dict)
                or set(env_cfg.keys()) - allowed_env
                or any(not isinstance(v, str) for v in env_cfg.values())
            ):
                raise ValueError("Invalid blind_sandbox_env")
        if "force_resolve" in payload and type(payload["force_resolve"]) is not bool:
            raise ValueError("force_resolve must be boolean")
        if kind == "m4_trial":
            tname = payload.get("trial_name")
            if not isinstance(tname, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", tname):
                raise ValueError("Invalid M4 trial_name")
            if "structural_change" in payload and payload["structural_change"] is not None:
                sc = payload["structural_change"]
                items = [sc] if isinstance(sc, str) else (list(sc) if isinstance(sc, list) else None)
                if items is None or any(not isinstance(x, str) or not x.strip() for x in items):
                    raise ValueError("structural_change must be a non-empty string or list of non-empty strings")
            if "change_rationale" in payload and payload["change_rationale"] is not None:
                if not isinstance(payload["change_rationale"], str) or not payload["change_rationale"].strip():
                    raise ValueError("change_rationale must be a non-empty string")
            validate_m4_trial_params(payload["device_id"], payload.get("base_archive_dir", ""), payload.get("parameter_overrides"))
    if kind == "planar_candidate":
        from .planar_candidate import validate_payload
        validate_payload(payload)
    if "controlled_fault" in payload and type(payload["controlled_fault"]) is not bool:
        raise ValueError("controlled_fault must be boolean")
    if "calibrated" in payload and type(payload["calibrated"]) is not bool:
        raise ValueError("calibrated must be boolean")
    if "paired_pso" in payload and type(payload["paired_pso"]) is not bool:
        raise ValueError("paired_pso must be boolean")
    if "knowledge" in payload and type(payload["knowledge"]) is not bool:
        raise ValueError("knowledge must be boolean")
    if "cma_es" in payload and type(payload["cma_es"]) is not bool:
        raise ValueError("cma_es must be boolean")
    if payload.get("paired_pso") and payload.get("cma_es"):
        raise ValueError("Select one numerical experiment per job")


def _summary(row, base):
    base = Path(base).resolve()
    d = dict(row)
    d["payload"] = json.loads(d["payload"])
    d["job_dir"] = str((base / d["id"]).resolve())
    d["result_path"] = str(base / d["id"] / "result.json") if d["state"] == "completed" else None
    return d


class RequestConflict(ValueError):
    pass


class BudgetExceeded(ValueError):
    pass


def submit_job(kind, payload, timeout_s=1800, *, autostart=True, base=BASE,
               previous_job=None, request_id=None, tool_budget=None):
    _validate(kind, payload, timeout_s)
    if kind == "a_short_match":
        from .a_short_match import checked_length
        if tool_budget is None or tool_budget[2] != 1:
            raise ValueError("Submit through the budgeted A_short matching tool")
        payload = {"stub_length_mm": checked_length(payload.get("stub_length_mm", 10))}
    if request_id is not None and (not isinstance(request_id, str) or not builder.SAFE_NAME.fullmatch(request_id)):
        raise ValueError("Use a short ASCII request ID")
    if tool_budget is not None and request_id is None:
        raise ValueError("A tool submission requires a request ID")
    base = Path(base).resolve()
    job_id = "j_" + uuid4().hex[:18]
    new_job = True
    with _db(base) as db:
        if request_id is not None:
            db.execute("BEGIN IMMEDIATE")
            if tool_budget is None:
                db.execute("CREATE TABLE IF NOT EXISTS submission_keys (request_id TEXT PRIMARY KEY, job_id TEXT NOT NULL)")
                saved = db.execute("SELECT j.* FROM submission_keys k JOIN jobs j ON j.id=k.job_id "
                                   "WHERE k.request_id=?", (request_id,)).fetchone()
            else:
                scope, limit, solves = tool_budget
                db.execute("""CREATE TABLE IF NOT EXISTS tool_submissions (
                    scope TEXT NOT NULL, request_id TEXT NOT NULL, job_id TEXT NOT NULL UNIQUE,
                    solves INTEGER NOT NULL, PRIMARY KEY(scope, request_id))""")
                saved = db.execute("SELECT j.* FROM tool_submissions k JOIN jobs j ON j.id=k.job_id "
                                   "WHERE k.scope=? AND k.request_id=?", (scope, request_id)).fetchone()
            if saved is not None:
                existing = _summary(saved, base)
                if (existing["kind"], existing["payload"], existing["timeout_s"]) != (kind, payload, timeout_s):
                    raise RequestConflict("Request ID already used for a different job")
                job_id = existing["id"]
                if existing["state"] != "queued":
                    return existing
                new_job = False
            elif tool_budget is None:
                db.execute("INSERT INTO submission_keys VALUES(?,?)", (request_id, job_id))
            else:
                used = db.execute("SELECT COALESCE(SUM(solves),0) FROM tool_submissions WHERE scope=?",
                                  (scope,)).fetchone()[0]
                if solves > limit - used:
                    raise BudgetExceeded("Requested solves exceed the remaining tool budget")
                db.execute("INSERT INTO tool_submissions VALUES(?,?,?,?)", (scope, request_id, job_id, solves))
        if new_job:
            db.execute("INSERT INTO jobs(id,kind,payload,timeout_s,state,submitted,previous_job,agent_version) VALUES(?,?,?,?,?,?,?,?)",
                       (job_id, kind, json.dumps(payload, allow_nan=False), timeout_s, "queued", _now(), previous_job, _current_agent_version()))
    if autostart:
        try:
            cflags = subprocess.CREATE_NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen([_worker_python(), "-B", "-m", "rf_agent.jobs", "--base", str(base), "worker"],
                             cwd=builder.ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                             stderr=subprocess.DEVNULL, creationflags=cflags)
        except OSError as exc:
            with _db(base) as db:
                db.execute("UPDATE jobs SET message=? WHERE id=? AND state='queued'", (f"Start worker manually: {exc}", job_id))
    return get_job(job_id, base=base)


@contextmanager
def _worker_lock(base):
    import msvcrt
    with (base / "worker.lock").open("a+b") as f:
        f.seek(0)
        try:
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            if exc.errno not in (11, 13, 36):
                raise
            yield False
            return
        try:
            yield True
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def _interrupt_orphans(base):
    # Only called by the exclusive worker-lock owner. The old worker's exit closes
    # its private OS job handle and Windows terminates its process group.
    with _db(base) as db:
        db.execute("UPDATE jobs SET state='interrupted',finished=?,message=? WHERE state='running'",
                   (_now(), "Worker ended before recording completion. Previous outputs retained."))


def reconcile_orphans(*, base=BASE):
    """If no worker currently holds worker.lock, mark any stale 'running' jobs as interrupted."""
    base = Path(base).resolve()
    if not (base / "jobs.sqlite3").is_file():
        return False
    with _worker_lock(base) as owner:
        if owner:
            _interrupt_orphans(base)
            return True
    return False


@contextmanager
def _read_db(base):
    path = Path(base).resolve() / "jobs.sqlite3"
    if not path.is_file():
        yield None
        return
    conn = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def list_jobs(*, base=BASE):
    with _read_db(base) as db:
        if db is None or not db.execute("SELECT 1 FROM sqlite_master WHERE name='jobs'").fetchone():
            return []
        return [_summary(row, base) for row in db.execute("SELECT * FROM jobs ORDER BY rowid")]


def get_job(job_id, *, base=BASE, tool_scope=None):
    with _read_db(base) as db:
        if db is None or not db.execute("SELECT 1 FROM sqlite_master WHERE name='jobs'").fetchone():
            return None
        if tool_scope is None:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        elif not db.execute("SELECT 1 FROM sqlite_master WHERE name='tool_submissions'").fetchone():
            return None
        else:
            row = db.execute("SELECT j.* FROM jobs j JOIN tool_submissions s ON s.job_id=j.id "
                             "WHERE j.id=? AND s.scope=?", (job_id, tool_scope)).fetchone()
        return _summary(row, base) if row is not None else None


def retry_job(job_id, *, timeout_s=None, experiment_id=None, base=BASE, autostart=True):
    base = Path(base).resolve()
    row = get_job(job_id, base=base)
    if row and row["state"] == "running":
        with _worker_lock(base) as owner:
            if owner:
                _interrupt_orphans(base)
        row = get_job(job_id, base=base)
    if not row or row["state"] not in FAILURES:
        raise ValueError("Only a failed, timed out or interrupted job can be retried")
    payload = row["payload"].copy()
    if row["kind"] == "bench":
        # The failed attempt may already have an immutable experiment directory.
        # By default _execute will use the fresh queue ID for this new attempt.
        previous_experiment = payload.pop("experiment_id", job_id)
        if experiment_id is not None:
            payload["experiment_id"] = experiment_id
            _validate("bench", payload, row["timeout_s"] if timeout_s is None else timeout_s)
            if experiment_id == previous_experiment or (builder.ARCHIVE / "benchmarks" / experiment_id).exists():
                raise ValueError("A retry requires a new experiment ID")
    elif experiment_id is not None:
        raise ValueError("Only bench jobs accept an experiment ID")
    return submit_job(row["kind"], payload, row["timeout_s"] if timeout_s is None else timeout_s,
                      previous_job=job_id, base=base, autostart=autostart)


def _win_long_path(path: str | Path) -> str:
    """Return a Windows extended-length (\\\\?\\) path when needed to avoid MAX_PATH / WinError 145."""
    s = str(Path(path).resolve())
    if os.name == "nt" and not s.startswith("\\\\?\\"):
        return "\\\\?\\" + s
    return s


_PROTECTED_ARCHIVE_DIRS = frozenset({
    (builder.ARCHIVE / "srw_v4_fast_01").resolve(),
    (builder.ARCHIVE / "srw_v4_m1m4_iter2").resolve(),
})


def _is_protected_path(path: Path) -> bool:
    rp = path.resolve()
    return any(rp == prot or prot in rp.parents for prot in _PROTECTED_ARCHIVE_DIRS)


def rmtree_safe(path: str | Path) -> bool:
    """Safely remove a directory tree on Windows even with deep paths or read-only files."""
    target = Path(path)
    if not target.exists():
        return False

    def _onexc(func, p, exc):
        try:
            os.chmod(p, 0o777)
            func(p)
        except OSError:
            pass

    shutil.rmtree(_win_long_path(target), onexc=_onexc)
    return not target.exists()


def prune_hfss_solver_caches(
    archive_dir: str | Path | None = None,
    staging_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Prune *.aedtresults and temporary HFSS staging dirs when RF_AUTO_PRUNE_AEDTRESULTS == '1'."""
    if os.environ.get("RF_AUTO_PRUNE_AEDTRESULTS", "").strip() != "1":
        return {"enabled": False, "pruned_dirs": []}
    pruned: list[str] = []
    if archive_dir:
        arch = Path(archive_dir).resolve()
        if arch.exists() and not _is_protected_path(arch):
            cands = [arch] if arch.name.endswith(".aedtresults") else sorted(arch.rglob("*.aedtresults"))
            for item in cands:
                if item.is_dir() and not _is_protected_path(item):
                    if rmtree_safe(item):
                        pruned.append(str(item))
    if staging_dir:
        st = Path(staging_dir).resolve()
        allowed_roots = [Path(r"C:\hfss_work\rfa").resolve(), (Path(tempfile.gettempdir()) / "rf_hfss_work").resolve()]
        for env_key in ("RF_SOLVER_WORK_DIR", "RF_SOLVER_WORK_DIR_V3", "RF_SOLVER_WORK_DIR_V4"):
            env_work = os.environ.get(env_key, "").strip()
            if env_work:
                p_env = Path(env_work).resolve()
                if len(p_env.parts) >= 2:
                    allowed_roots.append(p_env)
        if (
            st.exists()
            and not _is_protected_path(st)
            and len(st.parts) >= 3
            and any(st.parent == root or root in st.parents for root in allowed_roots)
        ):
            if rmtree_safe(st):
                pruned.append(str(st))
    return {"enabled": True, "pruned_dirs": pruned}


_PRUNABLE_SOLVER_KINDS = frozenset({
    "m4_trial",
    "m4_audit_3d",
    "m4_reproduce",
    "planar_candidate",
    "a_short_match",
    "build",
    "repair",
    "standalone",
    *NATIVE_DEVICE_JOBS,
})


def _prune_job_caches(
    row_kind: str,
    job_id: str,
    opts: dict[str, Any] | None = None,
    result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Prune solver .aedtresults and temporary staging dirs across all HFSS job kinds."""
    opts = opts if isinstance(opts, dict) else {}
    bsx = opts.get("blind_sandbox_env") if isinstance(opts.get("blind_sandbox_env"), dict) else {}
    enabled_env = os.environ.get("RF_AUTO_PRUNE_AEDTRESULTS", "").strip() == "1"
    enabled_bsx = str(bsx.get("RF_AUTO_PRUNE_AEDTRESULTS", "") or "").strip() == "1"
    if not (enabled_env or enabled_bsx):
        return {"enabled": False, "pruned_dirs": []}

    work_base = str(
        bsx.get("RF_SOLVER_WORK_DIR") or os.environ.get("RF_SOLVER_WORK_DIR") or ""
    ).strip()
    if not work_base:
        from .m1_m4_tools import DEFAULT_M4_WORK_DIR
        work_base = DEFAULT_M4_WORK_DIR

    archive_dirs: list[Path] = []
    if isinstance(result, dict):
        if result.get("archive_dir"):
            archive_dirs.append(Path(str(result["archive_dir"])))
        if result.get("model"):
            archive_dirs.append(Path(str(result["model"])).parent)
        for att in result.get("attempts") or []:
            if isinstance(att, dict):
                art_model = ((att.get("artifacts") or {}).get("model") or {}).get("path")
                if art_model:
                    archive_dirs.append(Path(str(art_model)).parent)
        if result.get("current_run"):
            archive_dirs.append(builder.ARCHIVE / str(result["current_run"]))

    staging_dirs: list[Path] = []
    work_root = Path(work_base).resolve()
    if len(work_root.parts) >= 2:
        if row_kind == "m4_trial" and opts.get("trial_name"):
            cand = (work_root / str(opts["trial_name"])).resolve()
            if cand.parent == work_root:
                staging_dirs.append(cand)
        elif row_kind == "m4_audit_3d" and opts.get("device_id"):
            cand = (work_root / f"_3d_{str(opts['device_id'])[:12]}").resolve()
            if cand.parent == work_root:
                staging_dirs.append(cand)
        elif row_kind in ("planar_candidate", "a_short_match", "build", "repair", "standalone", *NATIVE_DEVICE_JOBS):
            if work_root.is_dir():
                for cand in work_root.glob(f"{job_id}*"):
                    if cand.is_dir() and cand.resolve().parent == work_root:
                        staging_dirs.append(cand)

    prev_prune = os.environ.get("RF_AUTO_PRUNE_AEDTRESULTS")
    prev_work = os.environ.get("RF_SOLVER_WORK_DIR")
    pruned: list[str] = []
    try:
        os.environ["RF_AUTO_PRUNE_AEDTRESULTS"] = "1"
        os.environ["RF_SOLVER_WORK_DIR"] = work_base
        seen_arch: set[Path] = set()
        for ad in archive_dirs:
            rp = ad.resolve()
            if rp not in seen_arch:
                seen_arch.add(rp)
                pruned.extend(prune_hfss_solver_caches(archive_dir=ad)["pruned_dirs"])
        seen_st: set[Path] = set()
        for sd in staging_dirs:
            rp = sd.resolve()
            if rp not in seen_st:
                seen_st.add(rp)
                pruned.extend(prune_hfss_solver_caches(staging_dir=sd)["pruned_dirs"])
    finally:
        if prev_prune is None:
            os.environ.pop("RF_AUTO_PRUNE_AEDTRESULTS", None)
        else:
            os.environ["RF_AUTO_PRUNE_AEDTRESULTS"] = prev_prune
        if prev_work is None:
            os.environ.pop("RF_SOLVER_WORK_DIR", None)
        else:
            os.environ["RF_SOLVER_WORK_DIR"] = prev_work
    return {"enabled": True, "pruned_dirs": sorted(set(pruned))}


def _latest_tree_mtime(watch_roots: list[Path]) -> float:
    """Return the latest file/directory mtime across watch_roots up to depth 6."""
    best = 0.0
    for root in watch_roots:
        if not root.exists():
            continue
        root_walk = _win_long_path(root)
        try:
            best = max(best, os.stat(root_walk).st_mtime)
        except OSError:
            continue
        for dp, dirs, fns in os.walk(root_walk):
            try:
                rel_depth = len(Path(dp).relative_to(root_walk).parts)
            except Exception:
                rel_depth = 0
            try:
                best = max(best, os.stat(dp).st_mtime)
            except OSError:
                pass
            for fn in fns:
                try:
                    best = max(best, os.stat(os.path.join(dp, fn)).st_mtime)
                except OSError:
                    pass
            if rel_depth >= 6:
                dirs[:] = []
    return best


def _run_owned(argv, directory, timeout_s, *, stall_timeout_s=None, watch_dirs=None, poll_interval_s=None):
    import win32con
    import win32event
    import win32file
    import win32job
    import win32process
    import win32security

    if stall_timeout_s is None:
        stall_timeout_s = float(os.environ.get("RF_JOB_STALL_TIMEOUT_S", "0") or 0)
    else:
        stall_timeout_s = float(stall_timeout_s)

    job = win32job.CreateJobObject(None, "RFDesignBench-" + uuid4().hex)
    handles = [job]
    try:
        info_class = win32job.JobObjectExtendedLimitInformation
        info = win32job.QueryInformationJobObject(job, info_class)
        info["BasicLimitInformation"]["LimitFlags"] |= win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        win32job.SetInformationJobObject(job, info_class, info)
        sa = win32security.SECURITY_ATTRIBUTES()
        sa.bInheritHandle = True
        si = win32process.STARTUPINFO()
        for attr, path, access, mode in [
            ("hStdInput", "NUL", win32con.GENERIC_READ, win32con.OPEN_EXISTING),
            ("hStdOutput", str(directory/"stdout.log"), win32con.GENERIC_WRITE, win32con.CREATE_ALWAYS),
            ("hStdError", str(directory/"stderr.log"), win32con.GENERIC_WRITE, win32con.CREATE_ALWAYS),
        ]:
            handle = win32file.CreateFile(path, access, win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE,
                                          sa, mode, win32con.FILE_ATTRIBUTE_NORMAL, None)
            handles.append(handle)
            setattr(si, attr, handle)
        si.dwFlags |= win32con.STARTF_USESTDHANDLES
        env = dict(os.environ, PYTHONPATH=str(builder.ROOT), PYTHONUTF8="1")
        proc, thread, pid, _ = win32process.CreateProcess(
            argv[0], subprocess.list2cmdline(argv), None, None, True,
            win32con.CREATE_SUSPENDED | win32process.CREATE_NO_WINDOW, env, str(directory), si)
        handles.extend([proc, thread])
        try:
            win32job.AssignProcessToJobObject(job, proc)
        except BaseException:
            win32process.TerminateProcess(proc, 1)
            raise
        win32process.ResumeThread(thread)
        if stall_timeout_s <= 0:
            state = win32event.WaitForSingleObject(proc, int(timeout_s * 1000))
            if state == win32event.WAIT_TIMEOUT:
                win32job.TerminateJobObject(job, 1460)
                win32event.WaitForSingleObject(proc, 5000)
                return "timed_out", 1460
        else:
            scan_dirs = [Path(directory)]
            if watch_dirs is not None:
                scan_dirs.extend(Path(d) for d in watch_dirs)
            else:
                env_work = os.environ.get("RF_SOLVER_WORK_DIR", "").strip()
                if env_work:
                    scan_dirs.append(Path(env_work))
            interval_s = float(poll_interval_s) if poll_interval_s is not None else min(30.0, max(0.05, stall_timeout_s / 4.0))
            poll_ms = max(10, int(interval_s * 1000))
            start_t = time.monotonic()
            last_activity = start_t
            last_mtime = _latest_tree_mtime(scan_dirs)
            while True:
                state = win32event.WaitForSingleObject(proc, poll_ms)
                if state != win32event.WAIT_TIMEOUT:
                    break
                now = time.monotonic()
                cur_mtime = _latest_tree_mtime(scan_dirs)
                if cur_mtime > last_mtime:
                    last_mtime = cur_mtime
                    last_activity = now
                if (now - start_t >= float(timeout_s)) or (now - last_activity >= stall_timeout_s):
                    why = "stall heartbeat timeout" if (now - last_activity >= stall_timeout_s) else "deadline exceeded"
                    try:
                        with (Path(directory) / "stderr.log").open("a", encoding="utf-8") as ef:
                            ef.write(f"\n[rf_jobs] Terminated job due to {why} (idle={now - last_activity:.1f}s, elapsed={now - start_t:.1f}s).\n")
                    except OSError:
                        pass
                    win32job.TerminateJobObject(job, 1460)
                    win32event.WaitForSingleObject(proc, 5000)
                    return "timed_out", 1460
        rc = win32process.GetExitCodeProcess(proc)
        return ("completed" if rc == 0 else "failed"), rc
    finally:
        for handle in reversed(handles):
            handle.Close()


def _sync_job_blind_env(opts: dict) -> None:
    """Apply the submitting session's blind sandbox env (or clear stale worker env)."""
    env_cfg = opts.get("blind_sandbox_env")
    for key in ("RF_BLIND_SANDBOX", "RF_BLIND_CASE_ROOT", "RF_BLIND_TRIAL_ROOT", "RF_AUTO_PRUNE_AEDTRESULTS", "RF_SOLVER_WORK_DIR"):
        os.environ.pop(key, None)
    if isinstance(env_cfg, dict):
        for key in ("RF_BLIND_SANDBOX", "RF_BLIND_CASE_ROOT", "RF_BLIND_TRIAL_ROOT", "RF_AUTO_PRUNE_AEDTRESULTS", "RF_SOLVER_WORK_DIR"):
            val = str(env_cfg.get(key, "") or "").strip()
            if val:
                os.environ[key] = val


def _record_m4_trial_changelog(job_id: str, opts: dict[str, Any], result: dict[str, Any]) -> None:
    """Append a versioned structural/parameter trial log into the M4 trial scope directory."""
    try:
        arch_raw = result.get("archive_dir")
        if not arch_raw:
            return
        scope_dir = Path(arch_raw).resolve().parent
        scope_dir.mkdir(parents=True, exist_ok=True)
        jsonl_path = scope_dir / "design_changelog.jsonl"
        md_path = scope_dir / "DESIGN_CHANGELOG.md"
        existing: list[dict[str, Any]] = []
        if jsonl_path.is_file():
            for lineno, line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines(), 1):
                line = line.strip()
                if line:
                    try:
                        existing.append(json.loads(line))
                    except json.JSONDecodeError as exc:
                        logging.getLogger(__name__).warning("Skipping corrupt changelog line %d in %s: %s", lineno, jsonl_path, exc)
        sc_raw = opts.get("structural_change")
        if isinstance(sc_raw, str):
            sc_list = [sc_raw.strip()] if sc_raw.strip() else []
        elif isinstance(sc_raw, list):
            sc_list = [str(x).strip() for x in sc_raw if str(x).strip()]
        else:
            sc_list = []
        entry: dict[str, Any] = {
            "schema": "rfdesignbench.m4_trial_change.v1",
            "version": f"v{len(existing) + 1}",
            "timestamp": _now(),
            "agent_version": _current_agent_version(),
            "job_id": job_id,
            "device_id": opts.get("device_id"),
            "trial_name": opts.get("trial_name"),
            "base_archive_dir": opts.get("base_archive_dir"),
            "parameter_overrides": dict(opts.get("parameter_overrides") or {}),
            "structural_changes": sc_list,
            "rationale": str(opts.get("change_rationale") or "").strip(),
            "status": result.get("status"),
            "model": result.get("model_path"),
            "touchstone": result.get("touchstone_path"),
        }
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")
        existing.append(entry)
        lines = [
            f"# M4 Trial Change Log (`{scope_dir.name}`)",
            "",
            "| 版本 | Agent | 器件 | 试算名 | 参数覆盖 | 结构修改说明 | 修改依据 | HFSS 证据 |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for e in existing:
            ov = json.dumps(e.get("parameter_overrides") or {}, ensure_ascii=False).replace("|", "/")
            sc_txt = "; ".join(e.get("structural_changes") or []) or "—"
            rat = (e.get("rationale") or "—").replace("|", "/").replace("\n", " ")
            ev_parts = [Path(str(e[k])).name for k in ("model", "touchstone") if e.get(k)]
            ev_txt = f"{e.get('status') or 'recorded'}" + (f" ({', '.join(ev_parts)})" if ev_parts else "")
            lines.append(
                f"| {e.get('version')} | `{e.get('agent_version', '—')}` | `{e.get('device_id')}` | "
                f"`{e.get('trial_name')}` | `{ov}` | {sc_txt.replace('|', '/')} | {rat} | {ev_txt} |"
            )
        lines.append("")
        md_path.write_text("\n".join(lines), encoding="utf-8")
    except Exception as exc:
        logging.getLogger(__name__).warning("Failed to record M4 trial changelog for %s: %s", job_id, exc)


def _execute(base, job_id):
    with _db(base) as db:
        row = db.execute("SELECT * FROM jobs WHERE id=? AND state='running'", (job_id,)).fetchone()
    if not row: raise ValueError("Job is not active")
    opts = json.loads(row["payload"])
    baseline = builder.ARCHIVE / opts["baseline_run_id"] if opts.get("baseline_run_id") else None
    if row["kind"] in NATIVE_DEVICE_JOBS:
        if row["kind"] == "wilkinson":
            from .wilkinson_feedback import run_design
        else:
            from .device_families import native_module
            run_design = native_module(row["kind"]).run_design
        result = run_design(job_id, opts.get("max_repairs", 1), base / job_id, opts.get("ir"),
                            baseline_run_id=opts.get("baseline_run_id"))
    elif row["kind"] == "a_short_match":
        from .a_short_match import solve
        result = solve(job_id, opts["stub_length_mm"], base / job_id)
    elif row["kind"] == "planar_candidate":
        from .planar_candidate import solve
        result = solve(job_id, opts, base / job_id)
    elif row["kind"] == "build":
        from .records import register_run
        result = builder.build_and_solve(opts.get("ir", builder.baseline_ir()), job_id)
        register_run(result["archive_dir"])
    elif row["kind"] == "m4_reproduce":
        from .m1_m4_tools import DEFAULT_M4_ARCHIVE_ROOT, m4_reproduce_device
        arch_root = (builder.ARCHIVE / opts["archive_scope"]) if opts.get("archive_scope") else DEFAULT_M4_ARCHIVE_ROOT
        result = m4_reproduce_device(
            opts["device_id"],
            archive_root=arch_root,
            force_resolve=bool(opts.get("force_resolve", False)),
        )
    elif row["kind"] == "field_export":
        from .field_job import execute
        result = execute(job_id, **opts)
    elif row["kind"] == "m4_audit_3d":
        _sync_job_blind_env(opts)
        from .m1_m4_tools import DEFAULT_M4_ARCHIVE_ROOT, m4_audit_3d_device, validate_archive_dir_in_runs
        if opts.get("archive_dir"):
            arch_target = validate_archive_dir_in_runs(opts["archive_dir"])
        else:
            arch_root = (builder.ARCHIVE / opts["archive_scope"]) if opts.get("archive_scope") else DEFAULT_M4_ARCHIVE_ROOT
            arch_target = arch_root / opts["device_id"]
        result = m4_audit_3d_device(
            opts.get("device_id"),
            archive_dir=arch_target,
            output_dir=opts.get("output_dir"),
        )
    elif row["kind"] == "m4_trial":
        _sync_job_blind_env(opts)
        from .m1_m4_tools import m4_run_trial
        result = m4_run_trial(
            opts["device_id"],
            base_archive_dir=opts["base_archive_dir"],
            trial_name=opts["trial_name"],
            parameter_overrides=opts["parameter_overrides"],
            archive_scope=opts.get("archive_scope"),
        )
        _record_m4_trial_changelog(job_id, opts, result)
    elif row["kind"] == "model_audit":
        from .model_audit import audit_model
        result = audit_model(opts["baseline_run_id"])
    elif row["kind"] in ("repair", "standalone"):
        from .feedback_loop import run_feedback
        if baseline is None:
            ir = opts.get("ir")
            if ir is None:
                from .synthesis import candidate_from_run
                candidate = candidate_from_run(opts.get("synthesis_run_id"),
                                               calibration_run_ids=opts.get("calibration_run_ids"))
                ir = candidate["geometry_ir"]
                (base / job_id / "synthesis.json").write_text(json.dumps(candidate, ensure_ascii=False, indent=2), "utf-8")
            built = builder.build_and_solve(ir, job_id + "_seed")
            baseline = Path(built["archive_dir"])
        result = run_feedback(baseline, job_id, max_repairs=opts.get("max_repairs", 1),
                              controlled_fault=opts.get("controlled_fault", False),
                              calibrated=row["kind"] == "standalone" or opts.get("calibrated", False))
        if row["kind"] == "standalone" and result["all_constraints_passed"]:
            from .model_audit import audit_model
            audit = audit_model(result["current_run"])
            receipt = {key: audit[key] for key in ("status", "report_path", "views")}
            receipt["report_sha256"] = hashlib.sha256(Path(audit["report_path"]).read_bytes()).hexdigest()
            result = dict(result, model_audit=receipt)
    elif row["kind"] == "bench":
        if opts.get("cma_es", False):
            from .cma_baseline import run_cma
            result = run_cma(baseline,opts.get("experiment_id",job_id))
        elif opts.get("paired_pso", False):
            from .paired_pso import run_pair
            result = run_pair(baseline, opts.get("experiment_id", job_id))
        else:
            from .ablation import run_benchmark
            result = run_benchmark(baseline, opts.get("experiment_id", job_id))
    else:
        from .controller import run_agent
        result = run_agent(opts["task"], baseline_dir=baseline, max_repairs=opts.get("max_repairs", 1),
                           knowledge=opts.get("knowledge",False))
    folder = base / job_id
    tmp = folder / "result.tmp"
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(folder / "result.json")
    if row["kind"] in _PRUNABLE_SOLVER_KINDS:
        try:
            _prune_job_caches(row["kind"], job_id, opts, result)
        except Exception:
            pass
    if result.get("status") not in ("SOLVED", "completed") and not (
            row["kind"] in ("model_audit", "m4_audit_3d") and result.get("status") in ("PASS", "FAIL")):
        raise RuntimeError(f"Workflow outcome: {result.get('status')}")


def _drain(base):
    _interrupt_orphans(base)
    while True:
        with _db(base) as db:
            row = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY rowid LIMIT 1").fetchone()
            if not row: return
            db.execute("UPDATE jobs SET state='running',started=? WHERE id=?", (_now(), row["id"]))
        folder = base / row["id"]
        msg = digest = None
        rc = None
        try:
            folder.mkdir()
            wdirs = None
            if row["kind"] in ("m4_trial", "m4_audit_3d", "m4_reproduce"):
                try:
                    opts = json.loads(row["payload"])
                    bsx = opts.get("blind_sandbox_env") or {}
                    wdir = str(bsx.get("RF_SOLVER_WORK_DIR") or os.environ.get("RF_SOLVER_WORK_DIR") or "").strip()
                    if not wdir:
                        from .m1_m4_tools import DEFAULT_M4_WORK_DIR
                        wdir = DEFAULT_M4_WORK_DIR
                    wbase = Path(wdir)
                    tname = str(opts.get("trial_name") or "").strip()
                    cand = (wbase / tname).resolve() if tname else None
                    if cand is not None and cand.parent == wbase.resolve() and cand.exists():
                        wdirs = [cand]
                    else:
                        wdirs = [wbase]
                except Exception:
                    wdirs = None
            argv = [_worker_python(), "-B", "-m", "rf_agent.jobs", "--base", str(base), "_execute", row["id"]]
            run_kwargs = {"watch_dirs": wdirs} if wdirs is not None else {}
            state, rc = _run_owned(argv, folder, row["timeout_s"], **run_kwargs)
            if state == "completed":
                digest = hashlib.sha256((folder / "result.json").read_bytes()).hexdigest()
            else:
                msg = f"Deadline exceeded ({row['timeout_s']} s)" if state == "timed_out" else "See stderr.log"
                if row["kind"] in _PRUNABLE_SOLVER_KINDS:
                    try:
                        _prune_job_caches(row["kind"], row["id"], json.loads(row["payload"]), result=None)
                    except Exception:
                        pass
        except Exception as exc:
            state, msg = "failed", f"{type(exc).__name__}: {exc}"
            if row["kind"] in _PRUNABLE_SOLVER_KINDS:
                try:
                    _prune_job_caches(row["kind"], row["id"], json.loads(row["payload"]), result=None)
                except Exception:
                    pass
        with _db(base) as db:
            db.execute("UPDATE jobs SET state=?,exit_code=?,finished=?,message=?,result_sha256=? WHERE id=?",
                       (state, rc, _now(), msg, digest, row["id"]))
        if state == "completed" and row["kind"] in {"build", "repair", "standalone", "design", *NATIVE_DEVICE_JOBS}:
            _learn_completed_job(base, row["id"])


def _learn_completed_job(base, job_id):
    try:
        from .case_library import learn
        receipt = learn(get_job(job_id, base=base))
    except Exception as exc:
        receipt = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    target = base / job_id / "case-learning.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(target)


def worker(*, base=BASE):
    base = Path(base).resolve()
    base.mkdir(parents=True, exist_ok=True)
    for _attempt in range(2):
        with _worker_lock(base) as owner:
            if not owner:
                return
            _drain(base)
        with _db(base) as db:
            if not db.execute("SELECT 1 FROM jobs WHERE state='queued' LIMIT 1").fetchone():
                return


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, default=BASE)
    cmds = p.add_subparsers(dest="op", required=True)
    sub = cmds.add_parser("submit")
    sub.add_argument("kind", choices=["build", "repair", "standalone", "design", "bench", "model_audit", *NATIVE_DEVICE_JOBS])
    sub.add_argument("--ir", type=Path)
    sub.add_argument("--baseline-run-id")
    sub.add_argument("--synthesis-run-id")
    sub.add_argument("--experiment-id")
    sub.add_argument("--task")
    sub.add_argument("--max-repairs", type=int)
    sub.add_argument("--controlled-fault", action="store_true", default=None)
    sub.add_argument("--paired-pso", action="store_true", default=None)
    sub.add_argument("--cma-es", action="store_true", default=None)
    sub.add_argument("--knowledge", action="store_true", default=None)
    sub.add_argument("--timeout", type=int, default=1800)
    sub.add_argument("--queue-only", action="store_true")
    cmds.add_parser("list")
    cmds.add_parser("worker")
    for op in ("status","retry","_execute"):
        parser = cmds.add_parser(op)
        parser.add_argument("job_id")
        if op == "retry":
            parser.add_argument("--timeout", type=int)
            parser.add_argument("--experiment-id")
    a = p.parse_args(argv)
    if a.op == "_execute":
        _execute(a.base, a.job_id)
        return 0
    if a.op == "worker":
        worker(base=a.base)
        return 0
    if a.op == "submit":
        fields = ("baseline_run_id", "synthesis_run_id", "experiment_id", "task", "max_repairs", "controlled_fault",
                  "paired_pso", "cma_es", "knowledge")
        payload = {key: getattr(a, key) for key in fields if getattr(a, key) is not None}
        if a.ir: payload["ir"] = json.loads(a.ir.read_text(encoding="utf-8"))
        result = submit_job(a.kind, payload, a.timeout, autostart=not a.queue_only, base=a.base)
    elif a.op == "retry":
        result = retry_job(a.job_id, timeout_s=a.timeout, experiment_id=a.experiment_id, base=a.base)
    elif a.op == "status":
        result = get_job(a.job_id, base=a.base)
        if not result: p.error("Unknown job ID")
    else:
        result = list_jobs(base=a.base)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
