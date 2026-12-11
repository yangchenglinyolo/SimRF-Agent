"""VCC 决策层：interactive 等待人工，auto 明确标记自动来源。

规则：
- 预览生成失败 / DFM FAIL / 未确认的 NEEDS_CONFIRMATION → blocked，禁止仿真；
- auto 模式绝不伪装 human；
- 非交互终端下若要求 interactive，直接 blocked，不能静默放行。
"""

from __future__ import annotations

import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.agent import design as design_mod
from tools.design_preview import preview as preview_mod

_PATCH_RE = re.compile(r"([a-z0-9_]+)\s*=\s*(-?\d+(?:\.\d+)?)")


def parse_patch(text: str) -> dict[str, float]:
    patch = {}
    for key, value in _PATCH_RE.findall(text or ""):
        if key in design_mod.EDITABLE_BOUNDS:
            patch[key] = float(value)
    return patch


def _write_record(run_dir: Path, record: dict[str, Any]) -> Path:
    vcc_dir = run_dir / "vcc"
    vcc_dir.mkdir(parents=True, exist_ok=True)
    path = vcc_dir / f"round_{record['round']:02d}_{record['stage']}_vcc.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def _finish(
    record: dict[str, Any], preview_meta: dict[str, Any] | None, run_dir: Path
) -> dict[str, Any]:
    record_path = _write_record(run_dir, record)
    record["record_path"] = str(record_path)
    if preview_meta and Path(preview_meta["path"]).exists():
        preview_mod.apply_decision(preview_meta["path"], record)
        record["preview_html"] = preview_meta["path"]
        manifest = preview_mod.refresh_manifest(
            preview_meta, extra_paths=[record_path]
        )
        record["manifest"] = manifest["path"]
        record["manifest_sha256"] = manifest["sha256"]
    return record


def request_decision(
    preview_meta: dict[str, Any] | None,
    *,
    run_dir: Path | str,
    round_index: int,
    stage: str,
    mode: str,
    dfm: dict[str, Any] | None = None,
    acknowledge_dfm: bool = False,
    auto_decision: str = "approve",
    notes: str = "",
    skip_vcc: bool = False,
    design_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    run_dir = Path(run_dir)
    now = datetime.now(timezone.utc).isoformat()
    design = design_spec or (preview_meta or {}).get("design") or {}
    base = {
        "round": round_index,
        "stage": stage,
        "mode": mode,
        "timestamp": now,
        "design_id": design.get("design_id"),
        "revision": design.get("revision"),
        "design_hash": design.get("design_hash"),
        "parameter_hash": design.get("parameter_hash"),
        "preview_path": (preview_meta or {}).get("path"),
        "preview_sha256": (preview_meta or {}).get("sha256"),
        "design_summary": (preview_meta or {}).get("artifacts", {}).get("design_summary.json"),
        "preview_manifest": (preview_meta or {}).get("manifest"),
        "preview_manifest_sha256": (preview_meta or {}).get("manifest_sha256"),
        "dfm_status": (dfm or {}).get("status"),
        "dfm_gate": (dfm or {}).get("gate"),
        "dfm_acknowledged": bool(acknowledge_dfm),
        "dfm_acknowledgement_source": "cli_flag" if acknowledge_dfm else None,
        "notes": notes,
        "blocked_gate": None,
    }

    if preview_meta is None:
        record = {**base, "decision": "blocked", "decision_source": "system",
                  "blocked_gate": "PREVIEW",
                  "reason": "预览生成失败，禁止提交仿真"}
        return _finish(record, None, run_dir)

    preview_design = preview_meta.get("design") or {}
    if design and preview_design.get("design_hash") != design.get("design_hash"):
        record = {**base, "decision": "blocked", "decision_source": "system",
                  "blocked_gate": "DESIGN_MISMATCH",
                  "reason": "预览对应的 DesignSpec 与当前 revision 不一致，禁止提交仿真"}
        return _finish(record, preview_meta, run_dir)

    if dfm and dfm.get("gate") == "block":
        failed = [c for c in dfm.get("checks", []) if c.get("status") == "FAIL"]
        record = {**base, "decision": "blocked", "decision_source": "system",
                  "blocked_gate": "DFM",
                  "reason": "DFM 存在硬性违规，禁止仿真: "
                            + "; ".join(c.get("title", "") for c in failed)}
        return _finish(record, preview_meta, run_dir)

    if dfm and dfm.get("gate") == "confirm" and not acknowledge_dfm:
        if mode == "interactive":
            print("[VCC] DFM 结果为 NEEDS_CONFIRMATION：")
            for item in dfm.get("checks", []):
                if item.get("status") == "NEEDS_CONFIRMATION":
                    print(f"  - {item.get('title')}: {item.get('message')}")
            answer = input("确认接受这些未确认项并继续？输入 yes 继续，其他任意键阻断: ").strip().lower()
            if answer != "yes":
                record = {**base, "decision": "blocked", "decision_source": "human",
                          "blocked_gate": "DFM_CONFIRM",
                          "reason": "人工拒绝接受 NEEDS_CONFIRMATION"}
                return _finish(record, preview_meta, run_dir)
            acknowledge_dfm = True
            base["dfm_acknowledged"] = True
            base["dfm_acknowledgement_source"] = "human"
        else:
            record = {**base, "decision": "blocked", "decision_source": "system",
                      "blocked_gate": "DFM_CONFIRM",
                      "reason": "DFM 需要确认；auto/skip 模式也必须显式 --acknowledge-dfm"}
            return _finish(record, preview_meta, run_dir)

    if skip_vcc:
        record = {**base, "decision": "approve", "decision_source": "skipped",
                  "reason": "--skip-vcc 显式跳过人工确认（DFM 检查仍已执行）",
                  "vcc_skipped": True}
        return _finish(record, preview_meta, run_dir)

    if mode == "interactive":
        if not sys.stdin.isatty():
            record = {**base, "decision": "blocked", "decision_source": "system",
                      "blocked_gate": "VCC",
                      "reason": "interactive 模式需要 TTY；当前无法读取人工决策"}
            return _finish(record, preview_meta, run_dir)
        print(f"[VCC] 预览文件: {preview_meta['path']}")
        print("[VCC] 可在浏览器打开核对拓扑、版图、层叠与 DFM，然后回到终端决策。")
        while True:
            answer = input("决策 approve / revise / reject: ").strip().lower()
            if answer in {"approve", "a"}:
                decision = "approve"
                break
            if answer in {"reject", "r"}:
                decision = "reject"
                break
            if answer in {"revise", "v"}:
                decision = "revise"
                notes = input("revise 参数（如 w70_mm=0.93, arm_end_x_mm=22.4）: ").strip()
                break
            print("请输入 approve、revise 或 reject。")
        record = {**base, "decision": decision, "decision_source": "human", "notes": notes}
        if decision == "revise":
            record["patch"] = parse_patch(notes)
            record["blocked_gate"] = "VCC_REVISE"
        elif decision == "reject":
            record["blocked_gate"] = "VCC"
    else:
        decision = auto_decision if auto_decision in {"approve", "reject"} else "approve"
        record = {
            **base, "decision": decision, "decision_source": "auto",
            "notes": notes or "auto 模式：预览已生成，未经过人审",
        }
        if decision == "reject":
            record["blocked_gate"] = "VCC"

    return _finish(record, preview_meta, run_dir)
