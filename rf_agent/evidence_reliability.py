"""Physical evidence reliability checks, deep-null comparisons, and 6-device baseline audits."""

from __future__ import annotations

import argparse
import cmath
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from phase0.scripts.compute_s4p_metrics import evaluate as evaluate_branchline

ROOT = Path(__file__).resolve().parents[1]
GHZ_SCALE = {"HZ": 1e-9, "KHZ": 1e-6, "MHZ": 1e-3, "GHZ": 1.0}


def sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest for a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _infer_n_ports(path: Path) -> int:
    match = re.fullmatch(r"\.s(\d+)p", path.suffix.lower())
    if not match:
        raise ValueError(f"Unsupported Touchstone extension: {path.name}")
    n_ports = int(match.group(1))
    if n_ports < 1:
        raise ValueError(f"Invalid port count {n_ports} in {path.name}")
    return n_ports


def _parse_options(line: str) -> tuple[float, str, float]:
    fields = iter(line[1:].upper().split())
    scale, fmt, z0 = 1.0, "MA", 50.0
    seen: set[str] = set()
    for field in fields:
        if field in GHZ_SCALE:
            key, scale = "unit", GHZ_SCALE[field]
        elif field in {"MA", "DB", "RI"}:
            key, fmt = "format", field
        elif field == "S":
            key = "parameter"
        elif field == "R":
            key = "impedance"
            z0 = float(next(fields, "nan"))
            if not math.isfinite(z0) or z0 <= 0:
                raise ValueError(f"Invalid Touchstone reference impedance: {z0}")
        else:
            raise ValueError(f"Unsupported Touchstone option: {field}")
        if key in seen:
            raise ValueError(f"Duplicate Touchstone option: {key}")
        seen.add(key)
    return scale, fmt, z0


def parse_touchstone(path: Path, n_ports: int | None = None) -> dict[str, Any]:
    """Parse an N-port Touchstone v1 file (.s2p/.s3p/.s4p/...) into a complex S-matrix array."""
    path = Path(path)
    if n_ports is None:
        n_ports = _infer_n_ports(path)
    text = path.read_text(encoding="utf-8-sig")
    port_names: dict[int, str] = {}
    options: tuple[float, str, float] | None = None
    tokens: list[str] = []
    for raw in text.splitlines():
        port_match = re.match(r"^\s*!\s*Port\[(\d+)\]\s*=\s*(\S+)", raw, re.I)
        if port_match:
            port_names[int(port_match.group(1))] = port_match.group(2)
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            if options is not None or tokens:
                raise ValueError("Touchstone requires a single option line before data")
            options = _parse_options(line)
            continue
        tokens.extend(line.split())
    if options is None:
        raise ValueError(f"Missing Touchstone option line in {path}")
    scale, fmt, z0 = options
    values = [float(tok) for tok in tokens]
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"Non-finite frequency or S-parameter in {path}")
    width = 1 + 2 * (n_ports * n_ports)
    if len(values) % width:
        raise ValueError(f"Incomplete Touchstone record in {path} (expected multiple of {width})")
    n_freq = len(values) // width
    if n_freq == 0:
        raise ValueError(f"No frequency points in {path}")

    freqs = np.empty(n_freq, dtype=float)
    s_mats = np.empty((n_freq, n_ports, n_ports), dtype=np.complex128)
    for row_idx in range(n_freq):
        row = values[row_idx * width : (row_idx + 1) * width]
        if row[0] < 0:
            raise ValueError(f"Negative frequency in {path}: {row[0]}")
        freqs[row_idx] = row[0] * scale
        for idx in range(n_ports * n_ports):
            a, b = row[1 + 2 * idx], row[2 + 2 * idx]
            if fmt == "MA":
                if a < 0:
                    raise ValueError(f"Negative MA magnitude in {path}: {a}")
                val = cmath.rect(a, math.radians(b))
            elif fmt == "DB":
                val = cmath.rect(10.0 ** (a / 20.0), math.radians(b))
            else:
                val = complex(a, b)
            # Touchstone 2-port uses S11, S21, S12, S22 column-major; N>=3 uses row-major S11, S12...
            if n_ports == 2:
                col, r = divmod(idx, 2)
                s_mats[row_idx, r, col] = val
            else:
                r, col = divmod(idx, n_ports)
                s_mats[row_idx, r, col] = val

    if np.any(np.diff(freqs) <= 0):
        raise ValueError(f"Touchstone frequencies must be strictly increasing in {path}")
    ordered_ports = [port_names[i] for i in range(1, n_ports + 1)] if len(port_names) == n_ports else []
    return {
        "n_ports": n_ports,
        "freqs_ghz": freqs,
        "S": s_mats,
        "format": fmt,
        "z0_ohm": z0,
        "port_names": ordered_ports,
        "port_map_raw": port_names,
        "path": str(path),
        "sha256": sha256_file(path),
    }


def check_physical_validity(
    ts: dict[str, Any],
    *,
    reciprocal: bool = True,
    passivity_tol: float = 0.005,
    reciprocity_tol: float = 0.01,
) -> dict[str, Any]:
    """Check passivity (max singular value <= 1 + tol) and reciprocity (|S - S^T| <= tol)."""
    s_mats = ts["S"]
    max_sv = 0.0
    max_sv_freq = float(ts["freqs_ghz"][0])
    max_rec_err = 0.0
    max_rec_freq = float(ts["freqs_ghz"][0])
    for freq, mat in zip(ts["freqs_ghz"], s_mats):
        sv = float(np.linalg.svd(mat, compute_uv=False)[0])
        if sv > max_sv:
            max_sv = sv
            max_sv_freq = float(freq)
        rec_err = float(np.max(np.abs(mat - mat.T)))
        if rec_err > max_rec_err:
            max_rec_err = rec_err
            max_rec_freq = float(freq)
    passivity_passed = max_sv <= 1.0 + passivity_tol
    reciprocity_passed = (max_rec_err <= reciprocity_tol) if reciprocal else True
    return {
        "valid": bool(passivity_passed and reciprocity_passed),
        "passivity_passed": bool(passivity_passed),
        "max_singular_value": max_sv,
        "max_singular_value_ghz": max_sv_freq,
        "passivity_limit": 1.0 + passivity_tol,
        "reciprocity_checked": reciprocal,
        "reciprocity_passed": bool(reciprocity_passed),
        "max_reciprocity_err": max_rec_err,
        "max_reciprocity_err_ghz": max_rec_freq,
        "reciprocity_limit": reciprocity_tol,
    }


def _db(x: np.ndarray | float) -> np.ndarray | float:
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-15))


def _align_frequencies(
    freqs_ref: np.ndarray,
    freqs_cand: np.ndarray,
    *,
    band_ghz: tuple[float, float] | None = None,
    freq_tol_ghz: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx_ref: list[int] = []
    idx_cand: list[int] = []
    common_f: list[float] = []
    for i, f_r in enumerate(freqs_ref):
        if band_ghz is not None and not (band_ghz[0] - freq_tol_ghz <= f_r <= band_ghz[1] + freq_tol_ghz):
            continue
        j = int(np.argmin(np.abs(freqs_cand - f_r)))
        if abs(float(freqs_cand[j]) - float(f_r)) <= freq_tol_ghz:
            idx_ref.append(i)
            idx_cand.append(j)
            common_f.append(float(f_r))
    if len(common_f) < 5:
        raise ValueError(f"Fewer than 5 aligned common frequency points ({len(common_f)})")
    return np.array(common_f), np.array(idx_ref, dtype=int), np.array(idx_cand, dtype=int)


def compare_sparam_reliability(
    ref_ts: dict[str, Any],
    cand_ts: dict[str, Any],
    *,
    band_ghz: tuple[float, float] | None = None,
    null_threshold_db: float = -20.0,
    freq_tol_ghz: float = 1e-6,
) -> dict[str, Any]:
    """Compare two Touchstone datasets with linear-magnitude and deep-null-aware metrics."""
    if ref_ts["n_ports"] != cand_ts["n_ports"]:
        raise ValueError("Cannot compare Touchstone files with different port counts")
    common_f, idx_r, idx_c = _align_frequencies(
        ref_ts["freqs_ghz"], cand_ts["freqs_ghz"], band_ghz=band_ghz, freq_tol_ghz=freq_tol_ghz
    )
    s_ref = ref_ts["S"][idx_r]
    s_cand = cand_ts["S"][idx_c]
    diff_complex = np.abs(s_cand - s_ref)
    diff_mag = np.abs(np.abs(s_cand) - np.abs(s_ref))

    n_ports = ref_ts["n_ports"]
    channels: dict[str, Any] = {}
    for r in range(n_ports):
        for c in range(n_ports):
            if r > c and np.max(np.abs(s_ref[:, r, c] - s_ref[:, c, r])) < 1e-4:
                continue
            key = f"S{r+1}{c+1}"
            ref_ch = s_ref[:, r, c]
            cand_ch = s_cand[:, r, c]
            ref_db = _db(ref_ch)
            cand_db = _db(cand_ch)
            db_diff = np.abs(cand_db - ref_db)
            outside_mask = (ref_db > null_threshold_db) & (cand_db > null_threshold_db)
            inside_mask = ~outside_mask

            i_ref_min = int(np.argmin(ref_db))
            i_cand_min = int(np.argmin(cand_db))
            has_deep_null = bool(ref_db[i_ref_min] <= null_threshold_db or cand_db[i_cand_min] <= null_threshold_db)
            entry: dict[str, Any] = {
                "max_complex_diff": float(np.max(np.abs(cand_ch - ref_ch))),
                "max_linear_mag_diff": float(np.max(np.abs(np.abs(cand_ch) - np.abs(ref_ch)))),
                "max_db_diff_all": float(np.max(db_diff)),
                "max_db_diff_outside_null": float(np.max(db_diff[outside_mask])) if np.any(outside_mask) else None,
                "has_deep_null": has_deep_null,
            }
            if has_deep_null:
                entry["deep_null"] = {
                    "ref_null_ghz": float(common_f[i_ref_min]),
                    "ref_null_db": float(ref_db[i_ref_min]),
                    "cand_null_ghz": float(common_f[i_cand_min]),
                    "cand_null_db": float(cand_db[i_cand_min]),
                    "delta_f_null_ghz": float(common_f[i_cand_min] - common_f[i_ref_min]),
                    "delta_null_depth_db": float(cand_db[i_cand_min] - ref_db[i_ref_min]),
                    "max_linear_mag_diff_inside_null": (
                        float(np.max(np.abs(np.abs(cand_ch[inside_mask]) - np.abs(ref_ch[inside_mask]))))
                        if np.any(inside_mask)
                        else None
                    ),
                }
            channels[key] = entry

    return {
        "ref_path": ref_ts["path"],
        "cand_path": cand_ts["path"],
        "common_points": int(len(common_f)),
        "aligned_band_ghz": [float(common_f[0]), float(common_f[-1])],
        "null_threshold_db": null_threshold_db,
        "max_complex_diff": float(np.max(diff_complex)),
        "rms_complex_diff": float(np.sqrt(np.mean(diff_complex**2))),
        "max_linear_mag_diff": float(np.max(diff_mag)),
        "channels": channels,
    }


def _parse_convergence(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8", errors="replace")

    def _search(pattern: str, cast=str):
        m = re.search(pattern, raw, re.M)
        return cast(m.group(1)) if m else None

    converged_str = _search(r"^Converged\s*:\s*(\S+)")
    passes = _search(r"^Completed\s*:\s*(\d+)", int)
    delta_s = _search(r"^Current\s*:\s*([0-9.eE+-]+)", float)
    target = _search(r"^Target\s*:\s*([0-9.eE+-]+)", float)
    consecutive = _search(r"^Current Consecutive Passes\s*:\s*(\d+)", int)
    req_consecutive = _search(r"^Target Consecutive Passes\s*:\s*(\d+)", int)
    converged = converged_str is not None and converged_str.lower() == "yes"
    gate_ok = bool(
        converged
        and passes is not None
        and delta_s is not None
        and target is not None
        and consecutive is not None
        and req_consecutive is not None
        and 0 <= delta_s <= target <= 0.02
        and passes >= consecutive >= req_consecutive >= 2
    )
    return {
        "file": str(path),
        "converged": converged,
        "passes": passes,
        "delta_s": delta_s,
        "target": target,
        "consecutive": consecutive,
        "required_consecutive": req_consecutive,
        "gate_passed": gate_ok,
    }


def _loaded_100ohm_gamma(ts: dict[str, Any]) -> np.ndarray:
    """Exact 2-port input reflection when P2 is terminated in 100 ohm (Gamma_L = 1/3)."""
    s = ts["S"]
    gamma_l = (100.0 - 50.0) / (100.0 + 50.0)
    return s[:, 0, 0] + (s[:, 0, 1] * s[:, 1, 0] * gamma_l) / (1.0 - s[:, 1, 1] * gamma_l)


def _audit_branchline_family() -> dict[str, Any]:
    ref_dir = ROOT / "runs/rf_agent/j_e03ff90e88c047d89f_r1"
    replays = [
        "j_06ed91e6eb4a4673b9_r1",
        "j_7b3477bf718e424e82_seed",
        "j_f4fa8b02443844e19d_seed",
    ]
    ref_ts = parse_touchstone(ref_dir / "coupler.s4p", n_ports=4)
    validity = check_physical_validity(ref_ts)
    conv = _parse_convergence(ref_dir / "convergence.prop")
    met = evaluate_branchline(ref_dir / "coupler.s4p", (3.1, 3.9))
    replay_diffs = {}
    for rid in replays:
        r_ts = parse_touchstone(ROOT / "runs/rf_agent" / rid / "coupler.s4p", n_ports=4)
        comp = compare_sparam_reliability(ref_ts, r_ts, band_ghz=(3.1, 3.9))
        replay_diffs[rid] = {
            "touchstone_sha256": r_ts["sha256"],
            "max_complex_diff": comp["max_complex_diff"],
            "max_linear_mag_diff": comp["max_linear_mag_diff"],
        }
    ir = json.loads((ref_dir / "geometry_ir.json").read_text(encoding="utf-8-sig"))
    return {
        "family_id": "branchline",
        "status": "VERIFIED_REFERENCE",
        "reference_run": "j_e03ff90e88c047d89f_r1",
        "model_path": str(ref_dir / "coupler.aedt"),
        "model_sha256": sha256_file(ref_dir / "coupler.aedt"),
        "touchstone_path": str(ref_dir / "coupler.s4p"),
        "touchstone_sha256": ref_ts["sha256"],
        "port_names": ref_ts["port_names"],
        "frequency_range_ghz": [float(ref_ts["freqs_ghz"][0]), float(ref_ts["freqs_ghz"][-1])],
        "frequency_points": int(len(ref_ts["freqs_ghz"])),
        "convergence": conv,
        "physical_validity": validity,
        "geometry_ir": ir["parameters"],
        "acceptance_passed": met["all_constraints_passed"],
        "key_metrics": {m["metric"]: round(m["worst_value"], 4) for m in met["metrics"]},
        "identical_replay_determinism": replay_diffs,
        "gaps": [],
    }


def _audit_wilkinson_family() -> dict[str, Any]:
    ref_dir = ROOT / "runs/rf_agent/wilkinson/wk_3p5_native_02"
    peer_dir = ROOT / "runs/rf_agent/wilkinson/wk_3p5_native_01"
    wide_ts = parse_touchstone(ref_dir / "divider.s3p", n_ports=3)
    acc_ts = parse_touchstone(ref_dir / "divider_acceptance.s3p", n_ports=3)
    peer_ts = parse_touchstone(peer_dir / "divider.s3p", n_ports=3)
    validity = check_physical_validity(acc_ts)
    conv = _parse_convergence(ref_dir / "convergence.prop")
    sweep_vs_acc = compare_sparam_reliability(wide_ts, acc_ts, band_ghz=(3.325, 3.675))
    peer_cmp = compare_sparam_reliability(wide_ts, peer_ts, band_ghz=(3.325, 3.675))

    s = acc_ts["S"]
    s11_db = _db(s[:, 0, 0])
    s22_db = _db(s[:, 1, 1])
    s33_db = _db(s[:, 2, 2])
    s21_db = _db(s[:, 1, 0])
    s31_db = _db(s[:, 2, 0])
    s23_db = _db(s[:, 1, 2])
    ir = json.loads((ref_dir / "geometry_ir.json").read_text(encoding="utf-8-sig"))
    return {
        "family_id": "wilkinson",
        "status": "VERIFIED_REFERENCE",
        "reference_run": "wk_3p5_native_02",
        "model_path": str(ref_dir / "divider.aedt"),
        "model_sha256": sha256_file(ref_dir / "divider.aedt"),
        "touchstone_path": str(ref_dir / "divider.s3p"),
        "touchstone_sha256": wide_ts["sha256"],
        "acceptance_touchstone_path": str(ref_dir / "divider_acceptance.s3p"),
        "acceptance_touchstone_sha256": acc_ts["sha256"],
        "port_names": acc_ts["port_names"],
        "frequency_range_ghz": [float(wide_ts["freqs_ghz"][0]), float(wide_ts["freqs_ghz"][-1])],
        "frequency_points": int(len(wide_ts["freqs_ghz"])),
        "acceptance_band_ghz": [3.325, 3.675],
        "acceptance_points": int(len(acc_ts["freqs_ghz"])),
        "convergence": conv,
        "physical_validity": validity,
        "geometry_ir": ir["parameters"],
        "key_metrics_3p325_3p675": {
            "worst_return_loss_all_ports_db": round(float(-max(np.max(s11_db), np.max(s22_db), np.max(s33_db))), 4),
            "min_isolation_s23_db": round(float(-np.max(s23_db)), 4),
            "max_amplitude_imbalance_db": round(float(np.max(np.abs(s21_db - s31_db))), 4),
            "worst_excess_insertion_loss_db": round(float(max(np.max(-s21_db), np.max(-s31_db)) - 3.0103), 4),
        },
        "interpolating_vs_discrete_acceptance": {
            "common_points": sweep_vs_acc["common_points"],
            "max_complex_diff": sweep_vs_acc["max_complex_diff"],
            "max_linear_mag_diff": sweep_vs_acc["max_linear_mag_diff"],
            "S11_deep_null": sweep_vs_acc["channels"]["S11"].get("deep_null"),
            "S23_deep_null": sweep_vs_acc["channels"]["S23"].get("deep_null"),
        },
        "repeatability_vs_wk_3p5_native_01": {
            "max_complex_diff": peer_cmp["max_complex_diff"],
            "max_linear_mag_diff": peer_cmp["max_linear_mag_diff"],
        },
        "gaps": [],
    }


def _audit_passive_20261126_case(family_id: str, case_dir_name: str, aedt_name: str, extra_gap: list[str]) -> dict[str, Any]:
    case_dir = ROOT / "runs/rf_agent/passive-designs-20261126" / case_dir_name
    ts = parse_touchstone(case_dir / "native.s2p", n_ports=2)
    validity = check_physical_validity(ts)
    conv = _parse_convergence(case_dir / "solve.conv")
    layout = json.loads((case_dir / "layout.json").read_text(encoding="utf-8-sig"))
    freqs = ts["freqs_ghz"]
    s = ts["S"]
    s21_db = _db(s[:, 1, 0])
    s11_db = _db(s[:, 0, 0])
    center_idx = int(np.argmin(np.abs(freqs - 2.4)))

    metrics: dict[str, Any] = {
        "center_ghz": float(freqs[center_idx]),
        "S11_2p4_db": round(float(s11_db[center_idx]), 4),
        "S21_2p4_db": round(float(s21_db[center_idx]), 4),
    }
    if family_id in ("stub_matching_open", "stub_matching_short", "two_section_transformer"):
        g100_db = _db(_loaded_100ohm_gamma(ts))
        sel = (freqs >= 1.92 - 1e-7) & (freqs <= 2.88 + 1e-7)
        metrics.update(
            G100_2p4_db=round(float(g100_db[center_idx]), 4),
            G100_worst_1p92_2p88_db=round(float(np.max(g100_db[sel])), 4),
            G100_worst_at_ghz=float(freqs[sel][int(np.argmax(g100_db[sel]))]),
        )
    elif family_id == "stepped_impedance_lpf":
        # Find 3 dB cutoff relative to DC/low-frequency S21 (1.2 GHz = -0.12 dB)
        below_3db = freqs[s21_db <= -3.0]
        metrics.update(
            S21_1p2_db=round(float(s21_db[0]), 4),
            S21_4p8_db=round(float(s21_db[-1]), 4),
            cutoff_3db_ghz=float(below_3db[0]) if len(below_3db) else None,
        )
    elif family_id == "parallel_coupled_bpf":
        peak_i = int(np.argmax(s21_db))
        pass_mask = s21_db >= (s21_db[peak_i] - 3.0)
        pass_freqs = freqs[pass_mask]
        metrics.update(
            peak_ghz=float(freqs[peak_i]),
            peak_s21_db=round(float(s21_db[peak_i]), 4),
            bw_3db_ghz=[float(pass_freqs[0]), float(pass_freqs[-1])],
            S21_1p2_db=round(float(s21_db[0]), 4),
            S21_4p8_db=round(float(s21_db[-1]), 4),
        )

    return {
        "family_id": family_id,
        "status": "CONVERGED_BASELINE_NEEDS_PROTOCOL_PARAM",
        "reference_run": case_dir_name,
        "model_path": str(case_dir / aedt_name),
        "model_sha256": sha256_file(case_dir / aedt_name),
        "touchstone_path": str(case_dir / "native.s2p"),
        "touchstone_sha256": ts["sha256"],
        "port_names": ts["port_names"],
        "frequency_range_ghz": [float(freqs[0]), float(freqs[-1])],
        "frequency_points": int(len(freqs)),
        "convergence": conv,
        "physical_validity": validity,
        "layout_nets": layout["nets"],
        "via": layout["via"],
        "key_metrics": metrics,
        "gaps": extra_gap,
    }


def audit_six_device_baselines(output_dir: Path | None = None) -> dict[str, Any]:
    """Run deterministic reliability audit across all 6 candidate L1 device families."""
    devices = [
        _audit_branchline_family(),
        _audit_wilkinson_family(),
        _audit_passive_20261126_case(
            "stub_matching_open",
            "open_match",
            "open_match.aedt",
            [
                "Port Z convention differs from 3.5 GHz builder (sheet [-0.762,0.035], IntLine end +0.035mm vs 0mm).",
                "Needs dedicated parameterized IR builder + frozen passband threshold for 100-ohm match.",
            ],
        ),
        _audit_passive_20261126_case(
            "stub_matching_short",
            "short_match",
            "short_match.aedt",
            [
                "Port Z convention differs from 3.5 GHz builder (sheet [-0.762,0.035], IntLine end +0.035mm).",
                "Contains via post; needs parameterized IR builder + frozen passband threshold.",
            ],
        ),
        _audit_passive_20261126_case(
            "two_section_transformer",
            "two_section",
            "two_section.aedt",
            [
                "Port Z convention differs from 3.5 GHz builder.",
                "Needs parameterized IR builder + frozen 100-ohm matching acceptance band.",
            ],
        ),
        _audit_passive_20261126_case(
            "stepped_impedance_lpf",
            "stepped_lpf",
            "stepped_lpf.aedt",
            [
                "Port Z convention differs from 3.5 GHz builder.",
                "Needs frozen cutoff frequency and stopband attenuation spec + parameterized IR builder.",
            ],
        ),
        _audit_passive_20261126_case(
            "parallel_coupled_bpf",
            "coupled_bpf_tuned",
            "coupled_bpf_tuned.aedt",
            [
                "Port Z convention differs from 3.5 GHz builder.",
                "Needs frozen passband ripple/IL/rejection spec + parameterized IR builder.",
            ],
        ),
    ]
    report = {
        "schema_version": "rfdesignbench.six_device_baseline_audit.v1",
        "protocol_ref": "benchmarks/protocol/evidence_reliability_v1.json",
        "all_archived_solves_converged_and_valid": all(
            d["convergence"]["gate_passed"] and d["physical_validity"]["valid"] for d in devices
        ),
        "devices": devices,
    }
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "six_device_baseline_audit.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        lines = [
            "# 六类无源器件 HFSS 基准可靠性审计报告 (2026-11-30)",
            "",
            f"- 审计依据协议: `benchmarks/protocol/evidence_reliability_v1.json`",
            f"- 所有既有归档求解收敛与物理一致性门禁全部通过: `{report['all_archived_solves_converged_and_valid']}`",
            "",
            "| 器件族 | 参考归档 | 收敛 (Passes / ΔS) | 无源性 max(σ) | 互易性 max|S-Sᵀ| | 关键实测指标 | 缺口/待办 |",
            "|---|---|---:|---:|---:|---|---|",
        ]
        for d in devices:
            c = d["convergence"]
            v = d["physical_validity"]
            gaps = "; ".join(d["gaps"]) if d["gaps"] else "已具备参数化模板与验收协议"
            lines.append(
                f"| `{d['family_id']}` | `{d['reference_run']}` | {c['passes']} / {c['delta_s']} | "
                f"{v['max_singular_value']:.5f} | {v['max_reciprocity_err']:.2e} | "
                f"`{json.dumps(d.get('key_metrics') or d.get('key_metrics_3p325_3p675'), ensure_ascii=False)}` | {gaps} |"
            )
        lines.extend(["", "## 证据溯源 (`.aedt` 与 Touchstone SHA-256)", ""])
        for d in devices:
            lines.append(
                f"- `{d['family_id']}`: model=`{d['model_path']}` (`{d['model_sha256'][:12]}...`), "
                f"data=`{d['touchstone_path']}` (`{d['touchstone_sha256'][:12]}...`)"
            )
        (output_dir / "six_device_baseline_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit six passive RF device baselines.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "runs/rf_agent/reliability_20261130",
        help="Directory to write audit JSON and Markdown reports.",
    )
    args = parser.parse_args()
    report = audit_six_device_baselines(args.output_dir)
    print(
        json.dumps(
            {
                "all_converged_and_valid": report["all_archived_solves_converged_and_valid"],
                "device_count": len(report["devices"]),
                "output_dir": str(args.output_dir),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
