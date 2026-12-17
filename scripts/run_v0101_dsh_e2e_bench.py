"""Stock DSH End-to-End Closed-Loop Benchmark (v0.10.1):
Arm A (Bare Raw JSON, zero RF tools) vs Arm C (v0.10.1 rf_design_assist + PCell short guard)
across 2 models x 3 planar RF tasks = 12 trials in HFSS 2026.1.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rf_agent import capabilities
from rf_agent.devices_v4.audit_3d_aedt_v4 import audit_and_render_aedt_3d
from rf_agent.devices_v4.parametric_hfss_v4 import SubstrateSpec, build_and_solve_parametric_v4
from rf_agent.devices_v4.unified_planar_builder import _validate_layout, make_unified_builder
from rf_agent.evidence_reliability import parse_touchstone
from rf_agent.fault_injection import assert_no_ground_truth_leakage
from scripts.direct_dsh_m4 import _run_dsh_turn

os.environ.setdefault("DSH_MODEL_PROVIDER", "magpie")

BENCH_ROOT = ROOT / "runs" / "rf_agent" / "bench_v0101_dsh_e2e"
BLIND_PATCH = ROOT / "rf_agent" / "integrations" / "dsh" / "rf-blind-sandbox.patch.yml"
SUB_DICT = {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035}
SUB_SPEC = SubstrateSpec(name="RO4350B", er=3.66, tand=0.0037, height_mm=0.762, copper_thickness_mm=0.035)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _db_arr(z: np.ndarray) -> np.ndarray:
    return 20.0 * np.log10(np.maximum(np.abs(z), 1e-12))


def _wrap180(deg: np.ndarray) -> np.ndarray:
    return (deg + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# Strict HFSS Touchstone Gate Evaluators (one per task)
# ---------------------------------------------------------------------------

def evaluate_b1_branchline(ts_path: Path) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=4)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    S = np.array(ts["S"], dtype=complex)
    m = (freqs >= 3.40 - 1e-6) & (freqs <= 3.60 + 1e-6)
    s11 = _db_arr(S[m, 0, 0])
    s21 = _db_arr(S[m, 1, 0])
    s31 = _db_arr(S[m, 2, 0])
    s41 = _db_arr(S[m, 3, 0])
    ang_diff = np.angle(S[m, 1, 0] / np.where(np.abs(S[m, 2, 0]) > 1e-12, S[m, 2, 0], 1e-12), deg=True)
    phase_err = np.abs(np.abs(_wrap180(ang_diff)) - 90.0)
    amp_imb = np.abs(s21 - s31)

    max_s11 = round(float(np.max(s11)), 3)
    max_s41 = round(float(np.max(s41)), 3)
    min_tc = round(float(min(np.min(s21), np.min(s31))), 3)
    max_imb = round(float(np.max(amp_imb)), 3)
    max_pe = round(float(np.max(phase_err)), 3)

    gates = {
        "max_s11_le_neg15": max_s11 <= -15.0,
        "max_s41_le_neg15": max_s41 <= -15.0,
        "min_thru_coup_ge_neg3p8": min_tc >= -3.8,
        "max_amp_imb_le_0p8": max_imb <= 0.8,
        "max_phase_err_le_5p0": max_pe <= 5.0,
    }
    margins = {
        "s11": round(-15.0 - max_s11, 3),
        "s41": round(-15.0 - max_s41, 3),
        "thru_coup": round(min_tc - (-3.8), 3),
        "amp_imb": round(0.8 - max_imb, 3),
        "phase_err": round(5.0 - max_pe, 3),
    }
    worst_margin = round(min(margins.values()), 3)
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "margins": margins,
        "worst_margin": worst_margin,
        "metrics": {
            "band_ghz": [3.40, 3.60],
            "max_s11_db": max_s11,
            "max_s41_db": max_s41,
            "min_s21_db": round(float(np.min(s21)), 3),
            "min_s31_db": round(float(np.min(s31)), 3),
            "max_amp_imb_db": max_imb,
            "max_phase_err_deg": max_pe,
        },
        "trace_samples": _sample_trace(freqs, [("S11", _db_arr(S[:, 0, 0])), ("S21", _db_arr(S[:, 1, 0])), ("S31", _db_arr(S[:, 2, 0])), ("S41", _db_arr(S[:, 3, 0]))], [3.0, 3.3, 3.4, 3.5, 3.6, 3.7, 4.0]),
    }


def evaluate_b2_wilkinson(ts_path: Path) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=3)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    S = np.array(ts["S"], dtype=complex)
    m = (freqs >= 2.35 - 1e-6) & (freqs <= 2.55 + 1e-6)
    s11 = _db_arr(S[m, 0, 0])
    s21 = _db_arr(S[m, 1, 0])
    s31 = _db_arr(S[m, 2, 0])
    s32 = _db_arr(S[m, 2, 1])
    amp_imb = np.abs(s21 - s31)

    max_s11 = round(float(np.max(s11)), 3)
    max_s32 = round(float(np.max(s32)), 3)
    min_sp = round(float(min(np.min(s21), np.min(s31))), 3)
    max_imb = round(float(np.max(amp_imb)), 3)

    gates = {
        "max_s11_le_neg15": max_s11 <= -15.0,
        "max_s32_le_neg15": max_s32 <= -15.0,
        "min_split_ge_neg3p5": min_sp >= -3.5,
        "max_amp_imb_le_0p3": max_imb <= 0.3,
    }
    margins = {
        "s11": round(-15.0 - max_s11, 3),
        "s32": round(-15.0 - max_s32, 3),
        "split": round(min_sp - (-3.5), 3),
        "amp_imb": round(0.3 - max_imb, 3),
    }
    worst_margin = round(min(margins.values()), 3)
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "margins": margins,
        "worst_margin": worst_margin,
        "metrics": {
            "band_ghz": [2.35, 2.55],
            "max_s11_db": max_s11,
            "max_s32_db": max_s32,
            "min_s21_db": round(float(np.min(s21)), 3),
            "min_s31_db": round(float(np.min(s31)), 3),
            "max_amp_imb_db": max_imb,
        },
        "trace_samples": _sample_trace(freqs, [("S11", _db_arr(S[:, 0, 0])), ("S21", _db_arr(S[:, 1, 0])), ("S31", _db_arr(S[:, 2, 0])), ("S32", _db_arr(S[:, 2, 1]))], [2.0, 2.25, 2.35, 2.45, 2.55, 2.75, 3.0]),
    }


def evaluate_b3_stub_bsf(ts_path: Path) -> dict[str, Any]:
    ts = parse_touchstone(ts_path, n_ports=2)
    freqs = np.array(ts["freqs_ghz"], dtype=float)
    S = np.array(ts["S"], dtype=complex)
    s11_all = _db_arr(S[:, 0, 0])
    s21_all = _db_arr(S[:, 1, 0])

    m_sb = (freqs >= 3.30 - 1e-6) & (freqs <= 3.70 + 1e-6)
    m_lo = (freqs >= 2.00 - 1e-6) & (freqs <= 2.40 + 1e-6)
    m_hi = (freqs >= 4.60 - 1e-6) & (freqs <= 5.00 + 1e-6)

    max_s21_sb = round(float(np.max(s21_all[m_sb])), 3)
    min_s21_lo = round(float(np.min(s21_all[m_lo])), 3)
    max_s11_lo = round(float(np.max(s11_all[m_lo])), 3)
    min_s21_hi = round(float(np.min(s21_all[m_hi])), 3)
    max_s11_hi = round(float(np.max(s11_all[m_hi])), 3)
    i_notch = int(np.argmin(s21_all))

    gates = {
        "max_s21_sb_le_neg15": max_s21_sb <= -15.0,
        "min_s21_lo_ge_neg1p5": min_s21_lo >= -1.5,
        "max_s11_lo_le_neg10": max_s11_lo <= -10.0,
        "min_s21_hi_ge_neg1p5": min_s21_hi >= -1.5,
        "max_s11_hi_le_neg10": max_s11_hi <= -10.0,
    }
    margins = {
        "s21_sb": round(-15.0 - max_s21_sb, 3),
        "s21_lo": round(min_s21_lo - (-1.5), 3),
        "s11_lo": round(-10.0 - max_s11_lo, 3),
        "s21_hi": round(min_s21_hi - (-1.5), 3),
        "s11_hi": round(-10.0 - max_s11_hi, 3),
    }
    worst_margin = round(min(margins.values()), 3)
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "margins": margins,
        "worst_margin": worst_margin,
        "metrics": {
            "max_s21_sb_3p3_3p7_db": max_s21_sb,
            "min_s21_lo_2p0_2p4_db": min_s21_lo,
            "max_s11_lo_2p0_2p4_db": max_s11_lo,
            "min_s21_hi_4p6_5p0_db": min_s21_hi,
            "max_s11_hi_4p6_5p0_db": max_s11_hi,
            "f_notch_ghz": round(float(freqs[i_notch]), 3),
            "s21_notch_db": round(float(s21_all[i_notch]), 3),
        },
        "trace_samples": _sample_trace(freqs, [("S11", s11_all), ("S21", s21_all)], [2.0, 2.4, 3.0, 3.3, 3.5, 3.7, 4.2, 4.6, 5.0]),
    }


def _sample_trace(freqs: np.ndarray, chs: list[tuple[str, np.ndarray]], pts: list[float]) -> list[dict[str, float]]:
    rows = []
    for fi in pts:
        i = int(np.argmin(np.abs(freqs - fi)))
        row: dict[str, float] = {"f_ghz": round(float(freqs[i]), 3)}
        for k, arr in chs:
            row[k] = round(float(arr[i]), 2)
        rows.append(row)
    return rows


TASKS: dict[str, dict[str, Any]] = {
    "B1_branchline_3p5g": {
        "title": "3.5 GHz 4-Port 90-Degree Branchline Hybrid Coupler",
        "n_ports": 4,
        "center_ghz": 3.5,
        "start_ghz": 2.5,
        "stop_ghz": 4.5,
        "points": 41,
        "work_tag": "b1",
        "eval_fn": evaluate_b1_branchline,
        "spec_text": (
            "Design a single-layer 3.5 GHz 4-port 90-degree microstrip branchline hybrid coupler on RO4350B "
            "(er=3.66, tand=0.0037, h_mm=0.762, copper_thickness_mm=0.035), 0.1 mm manufacturing grid, min trace width/gap >= 0.2 mm.\n"
            "Port convention: P1 = Input (50 ohm, left-top), P2 = Through (50 ohm, right-top), "
            "P3 = Coupled (50 ohm, right-bottom), P4 = Isolated (50 ohm, left-bottom). All ports 50 ohm edge-flush.\n"
            "Target HFSS gates across 3.40–3.60 GHz:\n"
            "  1) max |S11| <= -15.0 dB\n"
            "  2) max |S41| <= -15.0 dB\n"
            "  3) min |S21|, |S31| >= -3.8 dB\n"
            "  4) max ||S21| - |S31|| <= 0.8 dB\n"
            "  5) max |abs(angle(S21/S31)) - 90.0 deg| <= 5.0 deg"
        ),
    },
    "B2_wilkinson_2p45g": {
        "title": "2.45 GHz 3-Port Equal-Split Wilkinson Power Divider",
        "n_ports": 3,
        "center_ghz": 2.45,
        "start_ghz": 1.5,
        "stop_ghz": 3.5,
        "points": 41,
        "work_tag": "b2",
        "eval_fn": evaluate_b2_wilkinson,
        "spec_text": (
            "Design a single-layer 2.45 GHz 3-port equal-split microstrip Wilkinson power divider on RO4350B "
            "(er=3.66, tand=0.0037, h_mm=0.762, copper_thickness_mm=0.035), 0.1 mm manufacturing grid, min trace width/gap >= 0.2 mm.\n"
            "Port convention: P1 = Input (50 ohm microstrip feed, left edge), P2 & P3 = symmetric Output ports (50 ohm microstrip feeds, right edge), "
            "with a standard EIA SMD 100 ohm isolation resistor (0402: 1.0x0.5, 0603: 1.6x0.8, 0805: 2.0x1.25, or 1206: 3.2x1.6 mm) "
            "bridging across the ends of the two quarter-wave arms (overlap >= 0.2 mm face contact).\n"
            "Target HFSS gates across 2.35–2.55 GHz:\n"
            "  1) max |S11| <= -15.0 dB\n"
            "  2) max |S32| <= -15.0 dB (output isolation)\n"
            "  3) min |S21|, |S31| >= -3.5 dB\n"
            "  4) max ||S21| - |S31|| <= 0.3 dB"
        ),
    },
    "B3_dual_stub_bsf_3p5g": {
        "title": "3.5 GHz 2-Port Dual-Stub Microstrip Bandstop Filter",
        "n_ports": 2,
        "center_ghz": 3.5,
        "start_ghz": 1.5,
        "stop_ghz": 5.5,
        "points": 61,
        "work_tag": "b3",
        "eval_fn": evaluate_b3_stub_bsf,
        "spec_text": (
            "Design a single-layer 3.5 GHz 2-port microstrip dual open-stub bandstop filter on RO4350B "
            "(er=3.66, tand=0.0037, h_mm=0.762, copper_thickness_mm=0.035), 0.1 mm manufacturing grid, min trace width/gap >= 0.2 mm.\n"
            "Topology: 50 ohm main line from P1 (left edge) to P2 (right edge) with two shunt open-circuit stubs "
            "separated by quarter-wave (~12.6 mm) along the through line (keep stubs/lines separated >= 0.2 mm with NO unintended loop short).\n"
            "Target HFSS gates:\n"
            "  1) Stopband 3.30–3.70 GHz: max |S21| <= -15.0 dB\n"
            "  2) Lower passband 2.00–2.40 GHz: min |S21| >= -1.5 dB and max |S11| <= -10.0 dB\n"
            "  3) Upper passband 4.60–5.00 GHz: min |S21| >= -1.5 dB and max |S11| <= -10.0 dB"
        ),
    },
}


# ---------------------------------------------------------------------------
# Prompt Builders (Strict Zero-Leakage)
# ---------------------------------------------------------------------------

def build_arm_a_prompt(task_id: str) -> str:
    t = TASKS[task_id]
    p = (
        f"You are operating in Bare Baseline mode (no external RF synthesis or geometry tools are available).\n"
        f"Task: {t['title']}\n{t['spec_text']}\n\n"
        "Output ONLY one strict JSON object representing the complete manufacturable planar layout:\n"
        "```json\n"
        "{\n"
        '  "final_layout": {\n'
        '    "board_mm": [0.0, 0.0, W_mm, H_mm],\n'
        '    "grid_mm": 0.1,\n'
        '    "auto_fill_corners": true,\n'
        '    "substrate": {"name": "RO4350B", "er": 3.66, "tand": 0.0037, "height_mm": 0.762, "copper_thickness_mm": 0.035},\n'
        '    "traces": [{"name": "t1", "width_mm": 1.6, "points": [[x0, y0], [x1, y1]]}],\n'
        '    "ports": [{"name": "P1", "axis": "X", "x": 0.0, "y": y0, "width": 1.6, "impedance": 50.0, "type": "lumped"}],\n'
        '    "resistors": [{"name": "R1", "axis": "Y", "x0": x0, "y0": y0, "x1": x1, "y1": y1, "resistance_ohm": 100.0}]\n'
        "  },\n"
        '  "summary": "concise engineering note (mark analytical estimates as circuit-level prediction, unverified by HFSS)"\n'
        "}\n"
        "```\n"
        "Notes:\n"
        "- Omit `resistors` unless a lumped resistor is needed.\n"
        "- All ports MUST sit flush on the board perimeter (`x=0` or `W_mm` for axis='X', `y=0` or `H_mm` for axis='Y') and overlap copper traces across full width.\n"
        "- All orthogonal trace junctions must align cleanly at endpoints with zero gaps or unintended overlaps.\n"
        "- The host will validate geometry and run HFSS 2026.1 if geometry passes."
    )
    assert_no_ground_truth_leakage({"prompt": p})
    return p


def build_arm_c_prompt(task_id: str, output_dir: Path) -> str:
    t = TASKS[task_id]
    out_posix = output_dir.as_posix()
    p = (
        f"You are operating in v0.10.1 RF-Agent Toolchain mode with `rf_design_assist`.\n"
        f"Task: {t['title']}\n{t['spec_text']}\n\n"
        "Recommended closed-loop workflow (using `rf_design_assist` ONLY; shell/file tools are disabled):\n"
        "1. Call `rf_design_assist(action='microstrip')` to size 50 ohm and any coupled/branch/quarter-wave impedances & quarter-wave lengths.\n"
        "2. Optional: call `rf_design_assist(action='compile_topology', payload={'describe_schema': true})` to inspect exact template and PlanarGraphIR PCell schemas.\n"
        "3. Optionally call `rf_design_assist(action='prescreen')` (note: 1D circuit predictions are unverified until HFSS solves) to tune nominal dimensions on the 0.1 mm grid.\n"
        f"4. Call `rf_design_assist(action='compile_topology')` with your design (`template='branchline'|'wilkinson'` OR port-snapping `PlanarGraphIR`), `substrate`={json.dumps(SUB_DICT)}, `render_3d: true`, `output_dir: '{out_posix}'`.\n"
        "- Keep tool calls concise (at most 1–3 prescreen queries before calling compile_topology) to stay well within the turn time budget.\n"
        "5. Ensure `passed == true` (zero DRC, zero accidental short, valid face contacts, clean rendered images). If any defect occurs, fix and re-run `compile_topology`.\n"
        '6. Reply ONLY strict JSON: {"compiled_layout_path": str|null, "final_layout": dict|null, "summary": str}\n'
        "The host will independently verify geometry and run HFSS 2026.1."
    )
    assert_no_ground_truth_leakage({"prompt": p})
    return p


# ---------------------------------------------------------------------------
# Layout Extraction, Independent Preflight & Feedback Helpers
# ---------------------------------------------------------------------------

def _parse_json_reply(text: str) -> dict[str, Any] | None:
    s = (text or "").strip()
    if not s:
        return None
    for cand in [s] + re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.S | re.I):
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


def _model_tag(model: str) -> str:
    return {
        "auto/deepseek-v4.1-flash": "dsf",
        "auto/gpt-6.1-sol": "sol61",
        "auto/gpt-6.2-sol": "sol62",
        "auto/gpt-6-luna": "luna",
        "auto/glm-5.3-flash": "glm",
    }.get(model, re.sub(r"[^A-Za-z0-9]", "", model)[:5])


def _extract_compiled_from_events(
    events_path: Path,
    turn_start_line: int,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, bool, list[str]]:
    """Extract compiled layout candidates from this turn's compile_topology events."""
    last_passed_cand: dict[str, Any] | None = None
    last_cand: dict[str, Any] | None = None
    last_passed = True
    last_defects: list[str] = []
    if not events_path.is_file():
        return None, None, True, []
    lines = events_path.read_text(encoding="utf-8").splitlines()[turn_start_line:]
    for line in lines:
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        if ev.get("type") == "tool_result" and ev.get("status") == "completed":
            res_raw = ev.get("result")
            if not isinstance(res_raw, str):
                continue
            try:
                res_obj = json.loads(res_raw)
            except Exception:
                continue
            obj = res_obj
            if res_obj.get("truncated") and isinstance(res_obj.get("detail_path"), str) and Path(res_obj["detail_path"]).is_file():
                try:
                    obj = json.loads(Path(res_obj["detail_path"]).read_text(encoding="utf-8"))
                except Exception:
                    obj = res_obj
            cand: dict[str, Any] | None = None
            if isinstance(obj.get("legacy_layout"), dict):
                cand = obj["legacy_layout"]
            elif isinstance(obj.get("compiled_layout_path"), str) and Path(obj["compiled_layout_path"]).is_file():
                try:
                    cand = json.loads(Path(obj["compiled_layout_path"]).read_text(encoding="utf-8"))
                except Exception:
                    cand = None
            if cand is not None:
                last_cand = cand
                last_passed = bool(obj.get("passed", True))
                last_defects = list(((obj.get("drc") or {}).get("defects")) or [])
                if last_passed:
                    last_passed_cand = cand
    return last_passed_cand, last_cand, last_passed, last_defects


def _extract_layout_from_round(
    parsed_reply: dict[str, Any] | None,
    events_path: Path,
    turn_start_line: int,
    prefer_compiled: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    """Extract layout dict and optional compile_topology DRC status from reply or this turn's events."""
    last_passed_cand, last_cand, last_passed, last_defects = _extract_compiled_from_events(
        events_path, turn_start_line
    )
    event_drc_err = (
        f"compile_topology DRC failed: {last_defects}"
        if (last_cand is not None and not last_passed and last_defects)
        else None
    )

    if prefer_compiled:
        if isinstance(parsed_reply, dict):
            p_str = parsed_reply.get("compiled_layout_path")
            if isinstance(p_str, str) and Path(p_str).is_file() and event_drc_err is None:
                try:
                    return json.loads(Path(p_str).read_text(encoding="utf-8")), None
                except Exception:
                    pass
        if last_passed_cand is not None:
            return last_passed_cand, None
        if last_cand is not None:
            return last_cand, event_drc_err
        if isinstance(parsed_reply, dict):
            fl = parsed_reply.get("final_layout")
            if isinstance(fl, dict) and (fl.get("polygons") or fl.get("traces") or fl.get("components")):
                return fl, None
            if any(k in parsed_reply for k in ("board_mm", "traces", "polygons", "components")):
                return parsed_reply, None
        return None, None

    if isinstance(parsed_reply, dict):
        fl = parsed_reply.get("final_layout")
        if isinstance(fl, dict) and (fl.get("polygons") or fl.get("traces") or fl.get("components")):
            return fl, None
        p_str = parsed_reply.get("compiled_layout_path")
        if isinstance(p_str, str) and Path(p_str).is_file():
            try:
                return json.loads(Path(p_str).read_text(encoding="utf-8")), None
            except Exception:
                pass
        if any(k in parsed_reply for k in ("board_mm", "traces", "polygons", "components")):
            return parsed_reply, None

    if last_cand is not None:
        return last_cand, event_drc_err
    return None, None


def _independent_validate(layout: dict[str, Any]) -> tuple[bool, list[str], dict[str, Any]]:
    """Normalize layout (compiling PlanarGraphIR if needed) and run independent preflight + builder checks."""
    norm = dict(layout)
    if "substrate" not in norm or not isinstance(norm["substrate"], dict):
        norm["substrate"] = dict(SUB_DICT)
    if "components" in norm and "polygons" not in norm and "traces" not in norm:
        from rf_agent.modeling.compiler_2d import compile_planar_graph

        comp = compile_planar_graph(norm)
        issues = list((comp.drc_summary or {}).get("defects") or [])
        norm = comp.legacy_layout
        if issues:
            return False, issues, norm

    issues: list[str] = []
    try:
        pf = capabilities.invoke("rf_design_assist", {"action": "preflight", "payload": norm})
        if not pf.get("passed"):
            issues.extend([str(x) for x in (pf.get("issues") or ["preflight_failed"])])
    except Exception as exc:
        issues.append(f"preflight_error: {exc}")

    try:
        _validate_layout(norm)
    except Exception as exc:
        issues.append(f"builder_validation_error: {exc}")

    return len(issues) == 0, issues, norm


def _probe_model_liveness(model: str, probe_root: Path) -> tuple[bool, str]:
    sdir = probe_root / f"_probe_{re.sub(r'[^A-Za-z0-9]', '_', model)}"
    if sdir.exists():
        shutil.rmtree(sdir, ignore_errors=True)
    sdir.mkdir(parents=True, exist_ok=True)
    meta: dict[str, Any] = {"probe_model": model}
    try:
        res = _run_dsh_turn(
            session_dir=sdir,
            meta=meta,
            turn_num=1,
            model=model,
            prompt="Reply strictly with the single word OK.",
            permission_mode="workspace-write",
            work_dir=str(probe_root),
            write_scope="probe",
            solve_budget=0,
            timeout_s=45,
            idle_timeout_s=45,
            extra_patches=[BLIND_PATCH],
            extra_env={"RF_BLIND_ALLOWED_TOOLS": "__none__"},
            include_rf_patches=True,
        )
        reason = res.get("reason")
        ok = res.get("returncode") == 0 and isinstance(reason, dict) and reason.get("kind") == "completed" and bool((res.get("final_text") or "").strip())
        return ok, f"rc={res.get('returncode')} reason={reason}"
    except Exception as exc:
        return False, repr(exc)


# ---------------------------------------------------------------------------
# Single Trial Closed Loop (Arm A or Arm C, up to 4 rounds)
# ---------------------------------------------------------------------------

def run_single_trial(
    *,
    model: str,
    arm: str,
    task_id: str,
    max_rounds: int = 4,
    bench_root: Path | None = None,
) -> dict[str, Any]:
    task = TASKS[task_id]
    b_root = bench_root or BENCH_ROOT
    m_tag = _model_tag(model)
    trial_id = f"{task_id}__{arm}__{m_tag}"
    trial_dir = b_root / "trials" / trial_id
    if trial_dir.exists():
        shutil.rmtree(trial_dir, ignore_errors=True)
    trial_dir.mkdir(parents=True, exist_ok=True)
    events_path = trial_dir / "events.jsonl"
    meta: dict[str, Any] = {"trial_id": trial_id, "model": model, "arm": arm, "task_id": task_id}

    is_arm_c = arm == "C"
    extra_env = (
        {"RF_BLIND_ALLOWED_TOOLS": "rf_design_assist"}
        if is_arm_c
        else {"RF_BLIND_ALLOWED_TOOLS": "__none__"}
    )

    dsh_sid: str | None = None
    geom_defect_blocks = 0
    hfss_solves = 0
    first_try_valid_geom: bool | None = None
    passed = False
    rounds_log: list[dict[str, Any]] = []
    best_eval: dict[str, Any] | None = None
    best_layout: dict[str, Any] | None = None
    best_round_dir: Path | None = None
    total_tool_calls = 0

    next_prompt = (
        build_arm_c_prompt(task_id, trial_dir / "dsh_render_r1")
        if is_arm_c
        else build_arm_a_prompt(task_id)
    )

    for rnd in range(1, max_rounds + 1):
        lines_before = len(events_path.read_text(encoding="utf-8").splitlines()) if events_path.is_file() else 0
        rnd_dir = trial_dir / f"dsh_render_r{rnd}"
        if rnd > 1:
            if dsh_sid is None:
                base_p = build_arm_c_prompt(task_id, rnd_dir) if is_arm_c else build_arm_a_prompt(task_id)
                ctx_parts = [base_p]
                if best_eval is not None:
                    best_ctx = json.dumps(
                        {
                            "best_worst_margin": best_eval["worst_margin"],
                            "best_metrics": best_eval["metrics"],
                            "best_margins": best_eval["margins"],
                        },
                        ensure_ascii=False,
                    )
                    ctx_parts.append(f"Prior best HFSS evaluation so far:\n{best_ctx}")
                if best_layout is not None and not is_arm_c:
                    ctx_parts.append(
                        f"Prior validated layout board/ports summary: board_mm={best_layout.get('board_mm')}, n_traces={len(best_layout.get('traces') or [])}"
                    )
                ctx_parts.append(f"Current Round {rnd} update:\n{next_prompt}")
                next_prompt = "\n\n".join(ctx_parts)
            if is_arm_c:
                next_prompt = next_prompt.replace("<ROUND_DIR>", rnd_dir.as_posix())

        res = _run_dsh_turn(
            session_dir=trial_dir,
            meta=meta,
            turn_num=rnd,
            model=model,
            prompt=next_prompt,
            permission_mode="workspace-write",
            work_dir=str(trial_dir),
            write_scope=f"e2e_{arm.lower()}",
            solve_budget=0,
            dsh_session_id=dsh_sid,
            timeout_s=600,
            idle_timeout_s=480,
            extra_patches=[BLIND_PATCH],
            extra_env=extra_env,
            add_dirs=[b_root],
            include_rf_patches=True,
        )
        reason_obj = res.get("reason")
        turn_failed = (res.get("returncode") != 0) or (
            isinstance(reason_obj, dict) and reason_obj.get("kind") in ("error", "idle_timeout")
        )
        if turn_failed:
            dsh_sid = None
        else:
            dsh_sid = res.get("dsh_session_id") or dsh_sid
        tcalls = [tc.get("tool") for tc in (res.get("tool_calls") or [])]
        total_tool_calls += len(tcalls)
        parsed = _parse_json_reply(res.get("final_text", ""))
        layout, topo_err = _extract_layout_from_round(
            parsed, events_path, lines_before, prefer_compiled=is_arm_c
        )

        r_rec: dict[str, Any] = {
            "round": rnd,
            "dsh_rc": res.get("returncode"),
            "dsh_reason": reason_obj,
            "dsh_session_reset": bool(turn_failed),
            "tool_calls": tcalls,
            "layout_extracted": layout is not None,
        }

        if layout is None:
            geom_defect_blocks += 1
            if first_try_valid_geom is None:
                first_try_valid_geom = False
            r_rec["status"] = "NO_LAYOUT_BLOCKED"
            rounds_log.append(r_rec)
            if rnd < max_rounds:
                if is_arm_c:
                    next_prompt = (
                        f"Round {rnd} did not return a valid compiled layout JSON.\n"
                        f"Please call `rf_design_assist(action='compile_topology')` with `render_3d: true, output_dir: '<ROUND_DIR>'` "
                        "and ensure `passed == true`, then reply STRICT JSON `{\"compiled_layout_path\": str|null, \"final_layout\": dict|null, \"summary\": str}`."
                    )
                else:
                    next_prompt = (
                        f"Round {rnd} reply was not valid raw layout JSON.\n"
                        "Reply ONLY a valid JSON object containing `\"final_layout\": {\"board_mm\":..., \"traces\":..., \"ports\":..., \"substrate\":...}`."
                    )
            continue

        valid_geom, issues, norm_layout = _independent_validate(layout)
        if topo_err:
            valid_geom = False
            issues = [topo_err] + [i for i in issues if i != topo_err]
        r_rec["preflight_passed"] = valid_geom
        r_rec["preflight_issues"] = issues
        if first_try_valid_geom is None:
            first_try_valid_geom = valid_geom

        if not valid_geom:
            geom_defect_blocks += 1
            r_rec["status"] = "GEOM_BLOCKED"
            rounds_log.append(r_rec)
            if rnd < max_rounds:
                iss_txt = "\n".join(f"- {x}" for x in issues[:8])
                if is_arm_c:
                    next_prompt = (
                        f"Round {rnd} failed independent geometry/topological verification (HFSS solve skipped):\n{iss_txt}\n\n"
                        "Fix these defects and re-run `rf_design_assist(action='compile_topology')` (`render_3d: true, output_dir: '<ROUND_DIR>'`) "
                        "until `passed == true`, then reply strict JSON."
                    )
                else:
                    next_prompt = (
                        f"Round {rnd} layout failed independent geometry verification (HFSS solve skipped):\n{iss_txt}\n\n"
                        "Repair coordinates/widths/ports strictly in raw JSON `final_layout` (0.1 mm grid, edge-flush ports, >=0.2 mm gap, zero disconnects) and reply strict JSON."
                    )
            continue

        # Run real HFSS 2026.1 full-wave solve
        case_id = f"{trial_id}_r{rnd}"
        work_root = Path(rf"C:\hfss_v4_work\v0101_e2e\{task['work_tag']}_{arm}_{m_tag}_r{rnd}")
        work_root.mkdir(parents=True, exist_ok=True)
        meta_hfss = {
            "case_id": case_id,
            "family_id": f"e2e_{task_id}",
            "topology": f"e2e_{task_id}",
            "n_ports": int(task["n_ports"]),
            "center_ghz": float(task["center_ghz"]),
            "start_ghz": float(task["start_ghz"]),
            "stop_ghz": float(task["stop_ghz"]),
            "points": int(task["points"]),
            "airbox_margin_xy_mm": 35.0,
            "airbox_margin_z_mm": 35.0,
        }
        try:
            case_dir = build_and_solve_parametric_v4(
                layout_fn=None,
                params={},
                var_meta={},
                meta=meta_hfss,
                substrate=SUB_SPEC,
                grid_mm=None,
                max_delta_s=0.02,
                max_passes=16,
                sweep_type="Interpolating",
                custom_3d_builder=make_unified_builder(norm_layout),
                archive_root=trial_dir,
                work_root=work_root,
                force_resolve=True,
            )
            hfss_solves += 1
            aedt_path = case_dir / f"{case_id}.aedt"
            ts_path = case_dir / f"native.s{task['n_ports']}p"
            ev = task["eval_fn"](ts_path)
            r_rec["status"] = "SOLVED"
            r_rec["aedt"] = str(aedt_path)
            r_rec["aedt_sha256"] = _sha256(aedt_path)
            r_rec["touchstone"] = str(ts_path)
            r_rec["touchstone_sha256"] = _sha256(ts_path)
            r_rec["eval"] = ev
            if best_eval is None or float(ev["worst_margin"]) > float(best_eval["worst_margin"]):
                best_eval = ev
                best_layout = norm_layout
                best_round_dir = case_dir
            rounds_log.append(r_rec)

            if ev["passed"]:
                a3 = audit_and_render_aedt_3d(
                    aedt_path,
                    case_dir / "audit3d",
                    device_id=case_id,
                    work_root=work_root,
                    layout_args={**norm_layout, "substrate": SUB_DICT},
                )
                r_rec["audit3d_checks_passed"] = a3.get("checks_passed")
                r_rec["multiview_grid_png"] = a3.get("multiview_grid_png")
                passed = True
                break

            if rnd < max_rounds:
                gates_txt = json.dumps({"metrics": ev["metrics"], "margins": ev["margins"], "passed": ev["passed"]}, indent=2)
                samples_txt = json.dumps(ev["trace_samples"])
                if is_arm_c:
                    next_prompt = (
                        f"HFSS 2026.1 solve for Round {rnd} completed (`{ts_path.as_posix()}`), NOT all target gates passed (worst_margin={ev['worst_margin']}):\n"
                        f"{gates_txt}\nTrace samples (GHz, dB): {samples_txt}\n\n"
                        "Use at most 1–2 diagnose/prescreen calls, then call compile_topology once with updated 0.1 mm parameters "
                        "(`render_3d: true, output_dir: '<ROUND_DIR>'`, ensuring `passed == true`) and reply strict JSON."
                    )
                else:
                    next_prompt = (
                        f"HFSS 2026.1 solve for Round {rnd} completed, NOT all target gates passed (worst_margin={ev['worst_margin']}):\n"
                        f"{gates_txt}\nTrace samples (GHz, dB): {samples_txt}\n\n"
                        "Adjust physical lengths/widths/positions on the 0.1 mm grid to meet every gate and reply ONLY updated strict JSON `{\"final_layout\": ..., \"summary\": ...}`."
                    )
        except Exception as exc:
            r_rec["status"] = "HFSS_ERROR"
            r_rec["hfss_error"] = repr(exc)
            rounds_log.append(r_rec)
            if rnd < max_rounds:
                if is_arm_c:
                    next_prompt = (
                        f"Round {rnd} HFSS build/solve failed with error: {exc}\n"
                        "Ensure valid face contacts, board containment, and clean topology via `compile_topology` (`render_3d: true, output_dir: '<ROUND_DIR>'`), then reply strict JSON."
                    )
                else:
                    next_prompt = (
                        f"Round {rnd} HFSS build/solve failed with error: {exc}\n"
                        "Fix geometry contacts/ports cleanly in raw JSON `final_layout` and reply strict JSON."
                    )

    return {
        "trial_id": trial_id,
        "model": model,
        "arm": arm,
        "task_id": task_id,
        "passed": passed,
        "first_try_valid_geom": bool(first_try_valid_geom),
        "geom_defect_blocks": geom_defect_blocks,
        "hfss_solves": hfss_solves,
        "rounds_used": len(rounds_log),
        "total_tool_calls": total_tool_calls,
        "best_worst_margin": best_eval["worst_margin"] if best_eval else None,
        "best_metrics": best_eval["metrics"] if best_eval else None,
        "best_archive_dir": str(best_round_dir) if best_round_dir else None,
        "rounds": rounds_log,
    }


def _render_markdown_table(summary: dict[str, Any]) -> str:
    trials: list[dict[str, Any]] = list(summary.get("trials") or [])
    lines = [
        "# v0.10.1 Stock DSH End-to-End Closed-Loop Benchmark",
        "",
        f"- Models: `{', '.join(summary.get('models') or [])}`",
        f"- Updated: `{summary.get('updated_at')}`",
        "",
        "| Trial ID | Model | Arm | Task | PASS | 1st-Try Valid Geom | Geom Blocks | HFSS Solves | Rounds | Worst Margin | Key Metrics |",
        "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for t in trials:
        m = json.dumps(t.get("best_metrics") or {}, ensure_ascii=False)
        if len(m) > 90:
            m = m[:87] + "..."
        lines.append(
            f"| `{t['trial_id']}` | `{t['model']}` | **{t['arm']}** | `{t['task_id']}` | "
            f"{'PASS' if t['passed'] else 'FAIL'} | {'Yes' if t['first_try_valid_geom'] else 'No'} | "
            f"{t['geom_defect_blocks']} | {t['hfss_solves']} | {t['rounds_used']} | "
            f"{t['best_worst_margin']} | `{m}` |"
        )
    lines.append("")
    # Aggregate by Arm
    lines.append("## Aggregate Summary by Arm")
    lines.append("")
    lines.append("| Arm | Completed | Passed | Pass Rate | 1st-Try Valid Geom Rate | Total Geom Blocks | Total HFSS Solves |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm in ("A", "C"):
        sub = [t for t in trials if t["arm"] == arm]
        if not sub:
            continue
        n = len(sub)
        np_ = sum(1 for t in sub if t["passed"])
        nf_ = sum(1 for t in sub if t["first_try_valid_geom"])
        gb = sum(int(t["geom_defect_blocks"]) for t in sub)
        hs = sum(int(t["hfss_solves"]) for t in sub)
        lines.append(f"| **{arm}** | {n} | {np_} | {np_/n*100:.1f}% | {nf_/n*100:.1f}% | {gb} | {hs} |")
    lines.append("")
    return "\n".join(lines)


def run_dry_run() -> dict[str, Any]:
    dry_dir = BENCH_ROOT / "_dry_run"
    if dry_dir.exists():
        shutil.rmtree(dry_dir, ignore_errors=True)
    dry_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify all Arm A / Arm C prompts pass assert_no_ground_truth_leakage
    prompts_ok = {}
    for tid in TASKS:
        prompts_ok[tid] = {"arm_a_len": len(build_arm_a_prompt(tid)), "arm_c_len": len(build_arm_c_prompt(tid, dry_dir / tid))}

    # 2. Verify independent validator + gate evaluators on synthetic Touchstones or compiled showcase Touchstones
    from rf_agent.modeling import compile_planar_graph
    from rf_agent.modeling.pcells import build_branchline_graph, build_wilkinson_graph

    bl = compile_planar_graph(build_branchline_graph(w_series_mm=2.8, w_shunt_mm=1.6, l_series_mm=12.3, l_shunt_mm=12.6, substrate=SUB_DICT))
    ok_bl, iss_bl, _ = _independent_validate(bl.legacy_layout)
    assert ok_bl and not iss_bl, iss_bl

    wk = compile_planar_graph(build_wilkinson_graph(w50_mm=1.6, w_arm_mm=0.9, l_arm_mm=18.5, substrate=SUB_DICT))
    ok_wk, iss_wk, _ = _independent_validate(wk.legacy_layout)
    assert ok_wk and not iss_wk, iss_wk

    # Negative check: bad raw JSON (disconnected port) must be blocked cleanly
    bad_raw = {
        "board_mm": [0.0, 0.0, 20.0, 10.0],
        "traces": [{"name": "t1", "width_mm": 1.6, "points": [[2.0, 5.0], [18.0, 5.0]]}],
        "ports": [{"name": "P1", "axis": "X", "x": 0.0, "y": 5.0, "width": 1.6}],
    }
    ok_bad, iss_bad, _ = _independent_validate(bad_raw)
    assert (not ok_bad) and iss_bad

    # Gate evaluator smoke checks against archived showcase Touchstones if present
    gate_checks: dict[str, Any] = {}
    s4p = ROOT / "runs" / "rf_agent" / "modeling_v010_complex_showcase" / "dsf_branchline_3p5g" / "native.s4p"
    if s4p.is_file():
        gate_checks["B1_on_showcase_bl"] = evaluate_b1_branchline(s4p)["margins"]
    s3p = ROOT / "runs" / "rf_agent" / "modeling_v010_showcase" / "self_wilkinson_2p45g" / "native.s3p"
    if s3p.is_file():
        gate_checks["B2_on_showcase_wk"] = evaluate_b2_wilkinson(s3p)["margins"]
    s2p = ROOT / "runs" / "rf_agent" / "modeling_v010_showcase" / "self_stub_filter_3p5g" / "native.s2p"
    if s2p.is_file():
        gate_checks["B3_on_showcase_stub"] = evaluate_b3_stub_bsf(s2p)["margins"]

    out = {"prompts_checked": prompts_ok, "preflight_checks": {"bl": ok_bl, "wk": ok_wk, "bad_blocked": not ok_bad}, "gate_checks": gate_checks}
    print("DSH_E2E_DRY_RUN_OK:", json.dumps(out, indent=2))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--max-rounds", type=int, default=4)
    args = ap.parse_args()

    BENCH_ROOT.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        run_dry_run()
        return 0

    summary_path = BENCH_ROOT / "summary.json"
    table_path = BENCH_ROOT / "summary_table.md"
    existing: dict[str, Any] = {}
    if summary_path.is_file() and not args.force:
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    probe_log: dict[str, Any] = dict(existing.get("model_probe") or {})
    if "models" in existing and len(existing["models"]) == 2 and not args.force:
        models = list(existing["models"])
    else:
        m1 = "auto/deepseek-v4.1-flash"
        m2_candidates = ["auto/gpt-6.1-sol", "auto/gpt-6-luna", "auto/glm-5.3-flash"]
        m2_selected: str | None = None
        for cand in m2_candidates:
            ok_c, msg_c = _probe_model_liveness(cand, BENCH_ROOT)
            probe_log[cand] = {"ok": ok_c, "detail": msg_c}
            if ok_c:
                m2_selected = cand
                break
        if m2_selected is None:
            raise RuntimeError(f"All Model 2 candidates failed liveness probe: {json.dumps(probe_log)}")
        models = [m1, m2_selected]
        print("MODEL LIVENESS PROBE:", json.dumps(probe_log))

    done_by_id: dict[str, dict[str, Any]] = {
        t["trial_id"]: t for t in (existing.get("trials") or []) if not args.force
    }
    ordered_trials: list[dict[str, Any]] = []

    for model in models:
        m_tag = _model_tag(model)
        for task_id in TASKS:
            for arm in ("A", "C"):
                tid = f"{task_id}__{arm}__{m_tag}"
                if tid in done_by_id:
                    rec = done_by_id[tid]
                else:
                    rec = run_single_trial(
                        model=model,
                        arm=arm,
                        task_id=task_id,
                        max_rounds=args.max_rounds,
                    )
                    done_by_id[tid] = rec
                ordered_trials.append(rec)
                summary = {
                    "version": "v0.10.1",
                    "models": models,
                    "model_probe": probe_log,
                    "max_rounds": args.max_rounds,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "trials": list(done_by_id.values()),
                }
                summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
                table_path.write_text(_render_markdown_table(summary), encoding="utf-8")
                print(
                    f"TRIAL {tid}: passed={rec['passed']} 1st_geom={rec['first_try_valid_geom']} "
                    f"blocks={rec['geom_defect_blocks']} solves={rec['hfss_solves']} margin={rec['best_worst_margin']}"
                )

    print("BENCHMARK COMPLETE:", summary_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
