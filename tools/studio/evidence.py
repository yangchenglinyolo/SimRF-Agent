"""Select solver evidence by parameter hash, never by coincident revision numbers."""
import json

from tools.agent import design_spec


def collect(studio, data):
    current_hash = design_spec.sha256_json(data["params"])
    rows = []
    folder = studio.path(data["id"])
    for job in data["jobs"]:
        if job["kind"] != "simulation":
            continue
        verdict = job.get("verdict")
        if verdict:
            params = verdict.get("parameters") or (verdict.get("design") or {}).get("parameters")
            parameter_hash = design_spec.sha256_json(params) if params else None
            rows.append({"job_id": job["id"], "source": f"simulations/{job['id']}/run/verdict.json",
                         "kind": "verdict", "parameter_hash": parameter_hash,
                         "matches_current": parameter_hash == current_hash,
                         "status": verdict.get("status"), "reason": verdict.get("reason"),
                         "evaluation": verdict.get("evaluation"), "used_budget": verdict.get("used_budget"),
                         "version_consistency": verdict.get("version_consistency")})
        # Restrict reads to the owned run directory. Never follow model-provided artifact paths.
        run = folder / "simulations" / job["id"] / "run"
        if not run.resolve().is_relative_to(folder):
            continue
        for path in sorted(run.glob("*_observation.json"))[-12:]:
            if not path.resolve().is_relative_to(folder) or path.stat().st_size > 2_000_000:
                continue
            try:
                obs = json.loads(path.read_text(encoding="utf-8"))
                spec = obs.get("design") or {}
                ph = spec.get("parameter_hash")
                if not ph and spec.get("parameters"):
                    ph = design_spec.sha256_json(spec["parameters"])
                rows.append({"job_id": job["id"], "source": path.relative_to(folder).as_posix(),
                             "kind": "observation", "parameter_hash": ph, "matches_current": ph == current_hash,
                             **{key: obs.get(key) for key in ("status", "reason", "simulator", "stage", "design",
                                "raw_metrics", "violations", "simulation_result_status", "remaining_budget",
                                "physics_evidence", "dfm", "vcc")}})
            except (ValueError, OSError):
                continue
        log = run.parent / "console.log"
        if log.is_file() and log.resolve().is_relative_to(folder):
            # Failure logs are evidence of execution, not evidence of passing RF metrics.
            with log.open("rb") as source:
                source.seek(max(0, log.stat().st_size - 4000))
                tail = source.read().decode("utf-8", errors="replace")
            rows.append({"job_id": job["id"], "source": log.relative_to(folder).as_posix(), "kind": "log",
                         "matches_current": False, "status": job["status"], "tail": studio.safe_error(tail)})
    current = [row for row in rows if row["matches_current"]]
    history = [row for row in rows if not row["matches_current"]]
    return {"current_parameter_hash": current_hash, "current": current[-12:], "historical": history[-8:],
            "status": "CURRENT_EVIDENCE_AVAILABLE" if current else "HISTORICAL_ONLY" if rows else "NOT_RUN",
            "note": "只有 matches_current=true 的同参数证据可支持当前版本结论；INVALID/日志不能证明达标。"}
