#!/usr/bin/env python3
"""独立复核 HFSS 导出的 Touchstone 数据。

本文件刻意不 import ``emdesignarena.metrics`` 或 ``emdesignarena.touchstone``。
目的：用第二套独立实现解析 .sNp、提取指标并给出 PASS/FAIL/INVALID，
再与主评测器逐项比较，暴露“解析顺序、插值、边界、相位解缠”等实现错误。

输出：
    validation/independent_metrics.json

用法：
    python validation/independent_sparam_checker.py
    python validation/independent_sparam_checker.py --runs-root runs/hfss_baselines_v011
"""

from __future__ import annotations

import argparse
import cmath
import hashlib
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TASKS_DIR = ROOT / "benchmarks" / "tasks"
DEFAULT_RUNS = ROOT / "runs" / "hfss_baselines_v011"
DEFAULT_OUT = ROOT / "validation" / "independent_metrics.json"
DEFAULT_VALIDITY_OUT = ROOT / "validation" / "simulation_validity_report.json"

EPS = 1e-9
DB_FLOOR = -300.0
MIN_BAND_POINTS = 5
MIN_STOPBAND_POINTS = 3
MAX_GAP_RATIO = 5.0

DIRECTIONS = {
    **{
        m: "lower_is_better"
        for m in (
            "center_freq_error_pct",
            "passband_il_max_db",
            "passband_ripple_db",
            "group_delay_variation_ns",
            "coupling_error_db",
            "amplitude_imbalance_db",
            "phase_imbalance_deg",
            "rms_phase_error_deg",
            "mean_il_db",
            "il_variation_db",
            "excess_il_db",
            "split_ratio_error_db",
        )
    },
    **{
        m: "higher_is_better"
        for m in (
            "bw_3db_pct",
            "passband_rl_min_db",
            "stopband_attenuation_min_db",
            "return_loss_db",
            "isolation_db",
            "fbw_pct",
            "directivity_db",
            "phase_range_deg",
            "phase_bits_min",
            "phase_states_min",
        )
    },
}

ARTIFACT_NAMES = {
    "divider_3p5_wilkinson": ("wilkinson_3p5", "divider_3p5_baseline.s3p"),
    "coupler_3p5_branchline": ("branchline_3p5_protocol_v1", "coupler_3p5_baseline.s4p"),
    "filter_3p5_3rd_order_bpf": ("bpf_3p5_protocol_v1", "filter_3p5_baseline.s2p"),
    "phase_shifter_3p5_reflective": ("rtps_3p5", None),
}

PHASE_STATE_FILES = {
    "state_0": "phase_shifter_3p5_state_0.s2p",
    "state_1": "phase_shifter_3p5_state_1.s2p",
    "state_2": "phase_shifter_3p5_state_2.s2p",
}


class Invalid(Exception):
    """无法可信计算：对应 INVALID，不是性能 FAIL。"""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


# ---------------------------------------------------------------------------
# Touchstone 解析（独立实现）
# ---------------------------------------------------------------------------
class Touchstone:
    def __init__(self, path: Path, freqs, matrices, options, raw_points):
        self.path = path
        self.freqs = freqs
        self.matrices = matrices
        self.options = options
        self.raw_points = raw_points


def _frequency_scale(unit: str) -> float:
    return {"HZ": 1e-9, "KHZ": 1e-6, "MHZ": 1e-3, "GHZ": 1.0}[unit]


def parse_touchstone(path: Path, expected_ports: int) -> Touchstone:
    if not path.exists():
        raise Invalid("missing_touchstone", f"缺少 Touchstone 文件: {path}")
    text = path.read_text(encoding="utf-8", errors="replace")
    unit, fmt, resistance = "GHZ", "MA", 50.0
    tokens: list[str] = []
    for raw in text.splitlines():
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            fields = line.lstrip("#").split()
            i = 0
            while i < len(fields):
                token = fields[i].upper()
                if token in ("HZ", "KHZ", "MHZ", "GHZ"):
                    unit = token
                elif token in ("MA", "DB", "RI"):
                    fmt = token
                elif token == "S":
                    pass
                elif token == "R" and i + 1 < len(fields):
                    resistance = float(fields[i + 1])
                    i += 1
                elif token in ("Y", "Z", "G", "H"):
                    raise Invalid(
                        "unsupported_parameter",
                        f"{path.name}: 只支持 S 参数，发现 {token}",
                    )
                i += 1
            continue
        tokens.extend(line.split())

    if not tokens:
        raise Invalid("empty_touchstone", f"{path.name}: 没有数据行")
    try:
        numbers = [float(token) for token in tokens]
    except ValueError as exc:
        raise Invalid("non_numeric_touchstone", f"{path.name}: {exc}") from exc

    n = expected_ports
    per_point = 1 + 2 * n * n
    if len(numbers) % per_point:
        raise Invalid(
            "incomplete_record",
            f"{path.name}: {len(numbers)} 个数值不能被每点 {per_point} 个整除",
        )

    scale = _frequency_scale(unit)
    freqs: list[float] = []
    matrices: list[list[list[complex]]] = []
    raw_points = len(numbers) // per_point
    for offset in range(0, len(numbers), per_point):
        record = numbers[offset : offset + per_point]
        freqs.append(record[0] * scale)
        pairs = record[1:]
        matrix = [[0j] * n for _ in range(n)]
        # 二端口列优先；三端口及以上按行排列。
        for col in range(n):
            for row in range(n):
                idx = 2 * (col * n + row if n == 2 else row * n + col)
                a, b = pairs[idx], pairs[idx + 1]
                if fmt == "MA":
                    z = cmath.rect(a, math.radians(b))
                elif fmt == "DB":
                    z = cmath.rect(10.0 ** (a / 20.0), math.radians(b))
                else:
                    z = complex(a, b)
                matrix[row][col] = z
        matrices.append(matrix)

    if not freqs:
        raise Invalid("no_points", f"{path.name}: 没有解析出频点")
    if resistance != 50.0:
        raise Invalid(
            "reference_impedance_not_50",
            f"{path.name}: 参考阻抗 {resistance} ohm，任务要求 50 ohm",
        )
    return Touchstone(
        path=path,
        freqs=freqs,
        matrices=matrices,
        options={"unit": unit, "format": fmt, "resistance": resistance},
        raw_points=raw_points,
    )


def validate_touchstone(
    data: Touchstone,
    expected_ports: int,
    simulation_range: tuple[float, float],
    min_points: int,
) -> dict:
    checks = {
        "path": str(data.path),
        "ports": expected_ports,
        "points": len(data.freqs),
        "format": data.options["format"],
        "reference_impedance_ohm": data.options["resistance"],
        "finite": True,
        "monotonic": True,
        "passive": True,
        "reciprocal": True,
        "covers_simulation_range": True,
        "grid_ok": True,
        "max_abs_s": 0.0,
        "max_reciprocity_error": 0.0,
    }
    if len(data.freqs) < min_points:
        raise Invalid(
            "insufficient_points",
            f"{data.path.name}: 只有 {len(data.freqs)} 个频点，任务要求至少 {min_points}",
        )
    for a, b in zip(data.freqs, data.freqs[1:]):
        if not b > a:
            checks["monotonic"] = False
            raise Invalid("frequency_not_monotonic", f"{data.path.name}: 频率未严格递增")
    lo, hi = simulation_range
    if data.freqs[0] > lo + EPS or data.freqs[-1] < hi - EPS:
        checks["covers_simulation_range"] = False
        raise Invalid(
            "simulation_range_not_covered",
            f"{data.path.name}: 扫描 [{data.freqs[0]}, {data.freqs[-1]}] 未覆盖任务范围 [{lo}, {hi}]",
        )
    gaps = [b - a for a, b in zip(data.freqs, data.freqs[1:])]
    median_gap = sorted(gaps)[len(gaps) // 2] if gaps else 0.0
    if median_gap <= 0 or max(gaps) > MAX_GAP_RATIO * median_gap + EPS:
        checks["grid_ok"] = False
        raise Invalid(
            "frequency_grid_gap",
            f"{data.path.name}: 频点间隔异常 max={max(gaps):.6g}, median={median_gap:.6g}",
        )

    max_mag = 0.0
    max_recip = 0.0
    for matrix in data.matrices:
        for row in matrix:
            for z in row:
                if not (math.isfinite(z.real) and math.isfinite(z.imag)):
                    checks["finite"] = False
                    raise Invalid("non_finite_sparam", f"{data.path.name}: S 参数含 NaN/Inf")
                max_mag = max(max_mag, abs(z))
        for i in range(expected_ports):
            for j in range(i + 1, expected_ports):
                max_recip = max(
                    max_recip, abs(matrix[i][j] - matrix[j][i])
                )
    checks["max_abs_s"] = max_mag
    checks["max_reciprocity_error"] = max_recip
    if max_mag > 1.0 + 1e-3:
        checks["passive"] = False
        raise Invalid(
            "non_passive_data",
            f"{data.path.name}: max|S|={max_mag:.6g} 明显大于 1，数据不可信",
        )
    if max_recip > 1e-3:
        checks["reciprocal"] = False
        raise Invalid(
            "non_reciprocal_data",
            f"{data.path.name}: 互易性误差 {max_recip:.3g} 过大，端口/方向可能接错",
        )
    return checks


# ---------------------------------------------------------------------------
# 基础数值工具
# ---------------------------------------------------------------------------
def db20(z: complex) -> float:
    mag = abs(z)
    if mag <= 0 or not math.isfinite(mag):
        return DB_FLOOR
    return 20.0 * math.log10(mag)


def phase_deg(z: complex) -> float:
    return math.degrees(cmath.phase(z))


def wrap_180(value: float) -> float:
    if not math.isfinite(value):
        raise Invalid("non_finite_phase", f"相位不是有限值: {value!r}")
    return (value + 180.0) % 360.0 - 180.0


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    return ordered[n // 2] if n % 2 else 0.5 * (ordered[n // 2 - 1] + ordered[n // 2])


def interp(data: Touchstone, freq: float, value_fn) -> float:
    freqs = data.freqs
    if freq < freqs[0] - EPS or freq > freqs[-1] + EPS:
        raise Invalid("frequency_out_of_range", f"{freq} GHz 超出扫描范围")
    for i, f in enumerate(freqs):
        if abs(f - freq) <= EPS:
            return value_fn(i)
        if f > freq:
            if i == 0:
                break
            t = (freq - freqs[i - 1]) / (f - freqs[i - 1])
            return value_fn(i - 1) + t * (value_fn(i) - value_fn(i - 1))
    return value_fn(len(freqs) - 1)


def band_values(
    data: Touchstone, lo: float, hi: float, value_fn, min_points: int, name: str
) -> list[tuple[float, float]]:
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        raise Invalid("invalid_band", f"{name} 区间非法 [{lo}, {hi}]")
    values = [
        (f, value_fn(i))
        for i, f in enumerate(data.freqs)
        if lo - EPS <= f <= hi + EPS
    ]
    if not any(abs(f - lo) <= EPS for f, _ in values):
        values.append((lo, interp(data, lo, value_fn)))
    if not any(abs(f - hi) <= EPS for f, _ in values):
        values.append((hi, interp(data, hi, value_fn)))
    values.sort(key=lambda item: item[0])
    if len(values) < min_points:
        raise Invalid(
            "insufficient_frequency_sampling",
            f"{name} 内只有 {len(values)} 个点，至少需要 {min_points}",
        )
    if len(values) >= 3:
        gaps = [b[0] - a[0] for a, b in zip(values, values[1:])]
        med = _median(gaps)
        if med > 0 and max(gaps) > MAX_GAP_RATIO * med + EPS:
            raise Invalid(
                "frequency_grid_gap",
                f"{name} 内相邻间隔异常 max={max(gaps):.6g}, median={med:.6g}",
            )
    return values


def band_indices(data: Touchstone, lo: float, hi: float, min_points: int, name: str) -> list[int]:
    idxs = [i for i, f in enumerate(data.freqs) if lo - EPS <= f <= hi + EPS]
    if len(idxs) < min_points:
        raise Invalid(
            "insufficient_frequency_sampling",
            f"{name} 内只有 {len(idxs)} 个原始频点，至少需要 {min_points}",
        )
    if len(idxs) >= 3:
        gaps = [data.freqs[b] - data.freqs[a] for a, b in zip(idxs, idxs[1:])]
        med = _median(gaps)
        if med > 0 and max(gaps) > MAX_GAP_RATIO * med + EPS:
            raise Invalid("frequency_grid_gap", f"{name} 内存在异常大的频点空隙")
    return idxs


def _crossing(values, start, step, level):
    i = start
    while 0 <= i + step < len(values):
        near, far = values[i], values[i + step]
        if far[1] <= level <= near[1]:
            if abs(near[1] - far[1]) <= 1e-15:
                return far[0]
            t = (level - near[1]) / (far[1] - near[1])
            return near[0] + t * (far[0] - near[0])
        i += step
    return None


def extract_3db(data: Touchstone) -> dict:
    values = [(f, db20(data.matrices[i][1][0])) for i, f in enumerate(data.freqs)]
    peak_index = max(range(len(values)), key=lambda i: values[i][1])
    level = values[peak_index][1] - 3.0
    f_low = _crossing(values, peak_index, -1, level)
    f_high = _crossing(values, peak_index, 1, level)
    if f_low is None or f_high is None:
        raise Invalid("no_3db_crossing", "找不到 |S21| 峰值两侧的 -3 dB 交叉点")
    if f_high <= f_low:
        raise Invalid("invalid_3db_band", "3 dB 带宽边缘非法")
    return {
        "f_low_GHz": f_low,
        "f_high_GHz": f_high,
        "fbw_pct": 2.0 * (f_high - f_low) / (f_high + f_low) * 100.0,
        "peak_db": values[peak_index][1],
    }


def _meets(value: float, threshold: float, higher_is_better: bool) -> bool:
    return value >= threshold - EPS if higher_is_better else value <= threshold + EPS


def _criterion_crossing(inside, outside, threshold):
    if abs(inside[1] - outside[1]) <= 1e-15:
        return outside[0]
    t = (threshold - outside[1]) / (inside[1] - outside[1])
    t = min(1.0, max(0.0, t))
    return outside[0] + t * (inside[0] - outside[0])


def criterion_bandwidth(data: Touchstone, value_fn, threshold: float, center: float):
    values = [(f, value_fn(i)) for i, f in enumerate(data.freqs)]
    center_index = min(range(len(values)), key=lambda i: abs(values[i][0] - center))
    if not _meets(values[center_index][1], threshold, True):
        raise Invalid(
            "center_does_not_meet_bandwidth_criterion",
            f"中心频点不满足带宽判据 {threshold}",
        )

    def scan(step):
        i = center_index
        while 0 <= i + step < len(values):
            near, far = values[i], values[i + step]
            if _meets(near[1], threshold, True) and not _meets(far[1], threshold, True):
                return _criterion_crossing(near, far, threshold), False
            i += step
        return (values[0][0] if step < 0 else values[-1][0]), True

    f_low, low_limited = scan(-1)
    f_high, high_limited = scan(1)
    if f_high <= f_low:
        raise Invalid("invalid_bandwidth_band", "带宽边缘非法")
    return {
        "f_low_GHz": f_low,
        "f_high_GHz": f_high,
        "fbw_pct": 2.0 * (f_high - f_low) / (f_high + f_low) * 100.0,
        "edge_limited": low_limited or high_limited,
    }


# ---------------------------------------------------------------------------
# 指标与任务状态
# ---------------------------------------------------------------------------
def metric_entry(task: dict, name: str, value_fn, details: dict | None = None) -> dict:
    limit = task.get("limits", {}).get(name)
    role = task.get("roles", {}).get(name, "hard")
    direction = DIRECTIONS.get(name)
    entry = {
        "value": None,
        "limit": limit,
        "direction": direction,
        "role": role,
        "status": "INVALID",
        "reason": "",
    }
    if limit is None or direction is None:
        entry["reason"] = "missing_limit_or_direction"
        return entry
    try:
        value = value_fn()
    except Invalid as exc:
        entry["reason"] = exc.code
        entry["details"] = {"message": exc.message, **(details or {})}
        return entry
    if direction == "lower_is_better":
        ok = float(value) <= float(limit) + EPS
    elif direction == "higher_is_better":
        ok = float(value) >= float(limit) - EPS
    else:
        ok = bool(value) is bool(limit)
    entry.update(
        value=value,
        status="PASS" if ok else "FAIL",
        reason="within_limit" if ok else "limit_violated",
    )
    if details:
        entry["details"] = details
    return entry


def finalize(task: dict, metrics: dict, data_checks: dict, files: list[str]) -> dict:
    invalid = [name for name, m in metrics.items() if m["status"] == "INVALID"]
    hard_failures = [
        name
        for name, m in metrics.items()
        if m["role"] == "hard" and m["status"] == "FAIL"
    ]
    soft_failures = [
        name
        for name, m in metrics.items()
        if m["role"] in ("soft", "record") and m["status"] == "FAIL"
    ]
    if invalid:
        status = "INVALID"
        hard_failures = []
        soft_failures = []
    elif hard_failures:
        status = "FAIL"
    else:
        status = "PASS"
    return {
        "task_id": task["task_id"],
        "device": task["device"],
        "status": status,
        "metrics": metrics,
        "invalid_reasons": [f"{name}: {metrics[name]['reason']}" for name in invalid],
        "hard_failures": hard_failures,
        "soft_failures": soft_failures,
        "data_validity": data_checks,
        "source_files": files,
    }


def _load_task(task_id: str) -> dict:
    path = TASKS_DIR / f"{task_id}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _load_single(task: dict, run_dir: Path, filename: str) -> tuple[Touchstone, dict]:
    data = parse_touchstone(run_dir / filename, expected_ports=task["ports"])
    checks = validate_touchstone(
        data,
        expected_ports=task["ports"],
        simulation_range=tuple(task["frequency_plan"]["simulation_GHz"]),
        min_points=int(task["frequency_plan"].get("grid_points_min", 401)),
    )
    return data, checks


# ---------------------------------------------------------------------------
# 功分器
# ---------------------------------------------------------------------------
def evaluate_divider(task: dict, run_dir: Path) -> dict:
    data, checks = _load_single(task, run_dir, ARTIFACT_NAMES[task["task_id"]][1])
    plan, roles = task["frequency_plan"], task["port_roles"]
    lo, hi = plan["band_GHz"]
    center = plan.get("center_GHz", 0.5 * (lo + hi))
    inp = roles["input_port"] - 1
    outs = [p - 1 for p in roles["output_ports"]]
    eta = [float(x) for x in task["target_metrics"]["target_power_share"]]
    s_db = lambda i, r, c: db20(data.matrices[i][r][c])

    def excess_il():
        worst = -1e9
        for out, share in zip(outs, eta):
            for _, v in band_values(data, lo, hi, lambda i, o=out: s_db(i, o, inp), MIN_BAND_POINTS, "band"):
                power = 10.0 ** (v / 10.0)
                worst = max(worst, 300.0 if power <= 0 else 10.0 * math.log10(share / power))
        return worst

    def split_error():
        target = 10.0 * math.log10(eta[0] / eta[1])
        a = band_values(data, lo, hi, lambda i: s_db(i, outs[0], inp), MIN_BAND_POINTS, "band")
        b = band_values(data, lo, hi, lambda i: s_db(i, outs[1], inp), MIN_BAND_POINTS, "band")
        return max(abs((va - vb) - target) for (_, va), (_, vb) in zip(a, b))

    def rl():
        return min(
            v
            for port in range(3)
            for _, v in band_values(
                data, lo, hi, lambda i, p=port: -s_db(i, p, p), MIN_BAND_POINTS, "band"
            )
        )

    def isolation():
        return min(
            v
            for _, v in band_values(
                data,
                lo,
                hi,
                lambda i: -s_db(i, outs[0], outs[1]),
                MIN_BAND_POINTS,
                "band",
            )
        )

    def phase_imbalance():
        idxs = band_indices(data, lo, hi, MIN_BAND_POINTS, "band")
        return max(
            abs(wrap_180(phase_deg(data.matrices[i][outs[0]][inp]) - phase_deg(data.matrices[i][outs[1]][inp])))
            for i in idxs
        )

    def fbw():
        threshold = float(task.get("fbw_criterion", {}).get("threshold_db", 10.0))
        result = criterion_bandwidth(
            data,
            lambda i: min(-s_db(i, p, p) for p in range(3)),
            threshold,
            center,
        )
        limit = float(task["limits"]["fbw_pct"])
        if result["edge_limited"] and result["fbw_pct"] < limit - EPS:
            raise Invalid(
                "bandwidth_edge_not_resolved",
                f"带宽判据在扫描边界仍未跌破阈值，无法证明达到 {limit}%",
            )
        return result["fbw_pct"]

    metrics = {
        "excess_il_db": metric_entry(task, "excess_il_db", excess_il),
        "return_loss_db": metric_entry(task, "return_loss_db", rl),
        "isolation_db": metric_entry(task, "isolation_db", isolation),
        "split_ratio_error_db": metric_entry(task, "split_ratio_error_db", split_error),
        "phase_imbalance_deg": metric_entry(task, "phase_imbalance_deg", phase_imbalance),
        "fbw_pct": metric_entry(task, "fbw_pct", fbw),
    }
    return finalize(task, metrics, checks, [str(data.path)])


# ---------------------------------------------------------------------------
# 分支线电桥
# ---------------------------------------------------------------------------
def evaluate_coupler(task: dict, run_dir: Path) -> dict:
    data, checks = _load_single(task, run_dir, ARTIFACT_NAMES[task["task_id"]][1])
    plan, roles = task["frequency_plan"], task["port_roles"]
    lo, hi = plan["band_GHz"]
    center = plan.get("center_GHz", 0.5 * (lo + hi))
    inp = roles["input_port"] - 1
    outs = [p - 1 for p in roles["output_ports"]]
    pairs = [(a - 1, b - 1) for a, b in roles["isolation_pairs"]]
    target = float(task["target_metrics"]["coupling_db"])
    phase_target = float(task["target_metrics"].get("phase_target_deg", 90.0))
    s_db = lambda i, r, c: db20(data.matrices[i][r][c])

    def coupling_error():
        return max(
            abs(v - target)
            for out in outs
            for _, v in band_values(
                data, lo, hi, lambda i, o=out: s_db(i, o, inp), MIN_BAND_POINTS, "band"
            )
        )

    def rl():
        return min(
            v
            for port in range(4)
            for _, v in band_values(
                data, lo, hi, lambda i, p=port: -s_db(i, p, p), MIN_BAND_POINTS, "band"
            )
        )

    def isolation():
        return min(
            v
            for a, b in pairs
            for _, v in band_values(
                data, lo, hi, lambda i, a=a, b=b: -s_db(i, a, b), MIN_BAND_POINTS, "band"
            )
        )

    def amplitude_imbalance():
        a = band_values(data, lo, hi, lambda i: s_db(i, outs[0], inp), MIN_BAND_POINTS, "band")
        b = band_values(data, lo, hi, lambda i: s_db(i, outs[1], inp), MIN_BAND_POINTS, "band")
        return max(abs(va - vb) for (_, va), (_, vb) in zip(a, b))

    def phase_imbalance():
        idxs = band_indices(data, lo, hi, MIN_BAND_POINTS, "band")
        return max(
            abs(
                wrap_180(
                    phase_deg(data.matrices[i][outs[0]][inp])
                    - phase_deg(data.matrices[i][outs[1]][inp])
                    - phase_target
                )
            )
            for i in idxs
        )

    def fbw():
        threshold = float(task.get("fbw_criterion", {}).get("threshold_db", 10.0))
        result = criterion_bandwidth(
            data,
            lambda i: min(-s_db(i, p, p) for p in range(4)),
            threshold,
            center,
        )
        limit = float(task["limits"]["fbw_pct"])
        if result["edge_limited"] and result["fbw_pct"] < limit - EPS:
            raise Invalid(
                "bandwidth_edge_not_resolved",
                f"带宽判据在扫描边界仍未跌破阈值，无法证明达到 {limit}%",
            )
        return result["fbw_pct"]

    def directivity():
        center_index = min(range(len(data.freqs)), key=lambda i: abs(data.freqs[i] - center))
        values = []
        for out in outs:
            coupling = -s_db(center_index, out, inp)
            for a, b in pairs:
                iso = min(-s_db(i, a, b) for i in range(len(data.freqs)))
                values.append(iso - coupling)
        return min(values)

    metrics = {
        "coupling_error_db": metric_entry(task, "coupling_error_db", coupling_error),
        "return_loss_db": metric_entry(task, "return_loss_db", rl),
        "isolation_db": metric_entry(task, "isolation_db", isolation),
        "amplitude_imbalance_db": metric_entry(task, "amplitude_imbalance_db", amplitude_imbalance),
        "phase_imbalance_deg": metric_entry(task, "phase_imbalance_deg", phase_imbalance),
        "fbw_pct": metric_entry(task, "fbw_pct", fbw),
        "directivity_db": metric_entry(task, "directivity_db", directivity),
    }
    return finalize(task, metrics, checks, [str(data.path)])


# ---------------------------------------------------------------------------
# 带通滤波器
# ---------------------------------------------------------------------------
def evaluate_filter(task: dict, run_dir: Path) -> dict:
    data, checks = _load_single(task, run_dir, ARTIFACT_NAMES[task["task_id"]][1])
    plan = task["frequency_plan"]
    passband = plan["passband_GHz"]
    stopbands = plan.get("stopbands_GHz", [])
    lo, hi = passband
    s21_db = lambda i: db20(data.matrices[i][1][0])
    il = lambda i: -s21_db(i)
    rl = lambda p: (lambda i: -db20(data.matrices[i][p][p]))

    def center_error():
        vals = band_values(data, lo, hi, s21_db, MIN_BAND_POINTS, "passband")
        peak = max(vals, key=lambda item: item[1])[0]
        return abs(peak - 0.5 * (lo + hi)) / (0.5 * (lo + hi)) * 100.0

    def bw_3db():
        result = extract_3db(data)
        if lo < result["f_low_GHz"] - 1e-6 or hi > result["f_high_GHz"] + 1e-6:
            raise Invalid(
                "passband_not_subset_of_3db_band",
                f"通带 {passband} 不在 3 dB 带内",
            )
        return result["fbw_pct"]

    def il_values():
        return band_values(data, lo, hi, il, MIN_BAND_POINTS, "passband")

    def worst_rl():
        return min(
            v
            for port in (0, 1)
            for _, v in band_values(
                data, lo, hi, rl(port), MIN_BAND_POINTS, "passband"
            )
        )

    def stopband():
        return min(
            min(
                v
                for _, v in band_values(
                    data, b0, b1, il, MIN_STOPBAND_POINTS, "stopband"
                )
            )
            for b0, b1 in stopbands
        )

    def group_delay():
        freqs = data.freqs
        phases = [phase_deg(data.matrices[i][1][0]) for i in range(len(freqs))]
        unwrapped = [phases[0]]
        for ph in phases[1:]:
            unwrapped.append(unwrapped[-1] + wrap_180(ph - unwrapped[-1]))
        taus = []
        for i in range(len(freqs) - 1):
            f1, f2 = freqs[i], freqs[i + 1]
            if f1 < lo - EPS or f2 > hi + EPS:
                continue
            df = f2 - f1
            if df <= 0:
                continue
            dphi = math.radians(unwrapped[i + 1] - unwrapped[i])
            taus.append(-dphi / (2.0 * math.pi * df))
        if len(taus) < 2:
            raise Invalid("insufficient_points_for_group_delay", "群时延有效点不足")
        return max(taus) - min(taus)

    metrics = {
        "center_freq_error_pct": metric_entry(task, "center_freq_error_pct", center_error),
        "bw_3db_pct": metric_entry(task, "bw_3db_pct", bw_3db),
        "passband_il_max_db": metric_entry(task, "passband_il_max_db", lambda: max(v for _, v in il_values())),
        "passband_ripple_db": metric_entry(
            task,
            "passband_ripple_db",
            lambda: max(v for _, v in il_values()) - min(v for _, v in il_values()),
        ),
        "passband_rl_min_db": metric_entry(task, "passband_rl_min_db", worst_rl),
        "stopband_attenuation_min_db": metric_entry(task, "stopband_attenuation_min_db", stopband),
        "group_delay_variation_ns": metric_entry(task, "group_delay_variation_ns", group_delay),
    }
    return finalize(task, metrics, checks, [str(data.path)])


# ---------------------------------------------------------------------------
# 三态反射式移相器
# ---------------------------------------------------------------------------
def evaluate_phase_shifter(task: dict, run_dir: Path) -> dict:
    plan = task["frequency_plan"]
    targets_meta = task["target_metrics"]
    declared = list(targets_meta["states"])
    targets = {k: float(v) for k, v in targets_meta["phase_target_deg"].items()}
    reference = task.get("reference_state")
    if not reference:
        raise Invalid("missing_reference_state", "任务卡缺少 reference_state")
    if reference not in declared:
        raise Invalid("reference_state_not_declared", f"{reference} 未在状态列表中")
    if set(declared) != set(targets):
        raise Invalid("target_phase_mismatch", "状态列表与目标相位不一致")
    eval_band = plan.get("evaluation_band_GHz")
    if not eval_band or len(eval_band) != 2:
        raise Invalid("missing_evaluation_band", "缺少 evaluation_band_GHz")
    eval_lo, eval_hi = float(eval_band[0]), float(eval_band[1])
    sim = plan.get("simulation_GHz")
    if sim and (eval_lo < sim[0] - EPS or eval_hi > sim[1] + EPS):
        raise Invalid("evaluation_band_outside_simulation", "评价带超出仿真范围")

    states: dict[str, Touchstone] = {}
    checks: dict[str, dict] = {}
    for name in declared:
        filename = PHASE_STATE_FILES.get(name, f"phase_shifter_3p5_{name}.s2p")
        state_path = run_dir / filename
        data = parse_touchstone(state_path, expected_ports=2)
        checks[name] = validate_touchstone(
            data,
            2,
            tuple(sim),
            int(plan.get("grid_points_min", 401)),
        )
        states[name] = data

    ref = states[reference]
    for name in declared:
        if len(states[name].freqs) != len(ref.freqs):
            raise Invalid("state_frequency_grid_mismatch", f"{name} 频点数不一致")
        for a, b in zip(states[name].freqs, ref.freqs):
            if abs(a - b) > 1e-9:
                raise Invalid("state_frequency_grid_mismatch", f"{name} 频点与参考态不一致")

    idxs = band_indices(ref, eval_lo, eval_hi, MIN_BAND_POINTS, "evaluation_band")
    ordered = sorted(declared, key=lambda name: targets[name])
    ranges, rms_values, mean_il, il_range, rl_values = [], [], [], [], []
    for i in idxs:
        ref_phase = phase_deg(ref.matrices[i][1][0])
        deltas = {
            name: wrap_180(phase_deg(states[name].matrices[i][1][0]) - ref_phase)
            for name in declared
        }
        unwrapped, prev = [], None
        for name in ordered:
            d = deltas[name]
            u = d if prev is None else prev + wrap_180(d - prev)
            unwrapped.append(u)
            prev = u
        ranges.append(max(unwrapped) - min(unwrapped))
        errs = [wrap_180(deltas[name] - targets[name]) ** 2 for name in declared]
        rms_values.append(math.sqrt(sum(errs) / len(errs)))
        ils = [-db20(states[name].matrices[i][1][0]) for name in declared]
        mean_il.append(sum(ils) / len(ils))
        il_range.append(max(ils) - min(ils))
        rl_values.append(
            min(
                -db20(states[name].matrices[i][p][p])
                for name in declared
                for p in (0, 1)
            )
        )

    def fbw():
        threshold = float(task.get("fbw_criterion", {}).get("threshold_db", 10.0))
        result = criterion_bandwidth(
            ref,
            lambda i: min(
                -db20(states[name].matrices[i][p][p])
                for name in declared
                for p in (0, 1)
            ),
            threshold,
            float(plan.get("center_GHz", 0.5 * (eval_lo + eval_hi))),
        )
        limit = float(task["limits"]["fbw_pct"])
        if result["edge_limited"] and result["fbw_pct"] < limit - EPS:
            raise Invalid(
                "bandwidth_edge_not_resolved",
                f"带宽判据在扫描边界仍未跌破阈值，无法证明达到 {limit}%",
            )
        return result["fbw_pct"]

    metrics = {
        "phase_range_deg": metric_entry(task, "phase_range_deg", lambda: min(ranges)),
        "rms_phase_error_deg": metric_entry(task, "rms_phase_error_deg", lambda: max(rms_values)),
        "mean_il_db": metric_entry(task, "mean_il_db", lambda: max(mean_il)),
        "il_variation_db": metric_entry(task, "il_variation_db", lambda: max(il_range)),
        "return_loss_db": metric_entry(task, "return_loss_db", lambda: min(rl_values)),
        "amplitude_imbalance_db": metric_entry(task, "amplitude_imbalance_db", lambda: max(il_range)),
        "fbw_pct": metric_entry(task, "fbw_pct", fbw),
        "phase_bits_min": metric_entry(task, "phase_bits_min", lambda: float(targets_meta.get("phase_bits", 0))),
        "phase_states_min": metric_entry(task, "phase_states_min", lambda: float(len(declared))),
    }
    combined_checks = {
        "states": checks,
        "frequency_grid_match": True,
        "evaluation_band_GHz": [eval_lo, eval_hi],
    }
    return finalize(
        task,
        metrics,
        combined_checks,
        [str(states[name].path) for name in declared],
    )


# ---------------------------------------------------------------------------
# 入口
# ---------------------------------------------------------------------------
EVALUATORS = {
    "power_divider": evaluate_divider,
    "coupler": evaluate_coupler,
    "filter": evaluate_filter,
    "phase_shifter": evaluate_phase_shifter,
}


def evaluate_all(runs_root: Path) -> dict:
    datasets = {}
    for task_id, (subdir, _) in ARTIFACT_NAMES.items():
        task = _load_task(task_id)
        evaluator = EVALUATORS[task["device"]]
        try:
            datasets[task_id] = evaluator(task, runs_root / subdir)
        except Invalid as exc:
            datasets[task_id] = {
                "task_id": task_id,
                "device": task["device"],
                "status": "INVALID",
                "metrics": {},
                "invalid_reasons": [f"{exc.code}: {exc.message}"],
                "hard_failures": [],
                "soft_failures": [],
                "data_validity": {},
                "source_files": [],
            }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "checker": str(Path(__file__).resolve()),
        "imports_metrics_module": False,
        "runs_root": str(runs_root),
        "datasets": datasets,
    }


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_validity_report(report: dict, runs_root: Path) -> dict:
    """区分尚未运行、数据无效和有效性能 FAIL，并记录独立证据哈希。"""
    benchmarks = []
    for task_id, (subdir, _) in ARTIFACT_NAMES.items():
        task = _load_task(task_id)
        run_dir = runs_root / subdir
        result = report["datasets"][task_id]
        required = list((task.get("hfss_setup") or {}).get("required_artifacts") or [])
        present = {path.name for path in run_dir.rglob("*") if path.is_file()} if run_dir.is_dir() else set()
        missing = [name for name in required if Path(name).name not in present]
        source_files = [Path(name) for name in result.get("source_files") or []]
        hashes = {path.name: _file_sha256(path) for path in source_files if path.is_file()}
        feedback_path = run_dir / "feedback_packet.json"
        verdict_path = run_dir / "verdict.json"
        feedback = json.loads(feedback_path.read_text(encoding="utf-8")) if feedback_path.is_file() else {}
        verdict = json.loads(verdict_path.read_text(encoding="utf-8")) if verdict_path.is_file() else {}
        workflow_invalid = feedback.get("status") == "INVALID" or verdict.get("evaluation_status") == "INVALID"
        evaluation_status = result.get("status")
        reported_invalid_reasons = result.get("invalid_reasons") or []
        hard_failures = result.get("hard_failures") or []
        if not present:
            status = "PENDING"
            simulation_validity = "PENDING"
            independent_review = "PENDING"
            blocking_reason = "该基准尚未运行，没有可用于独立复核的 HFSS 产物。"
        elif missing:
            status = "INVALID"
            simulation_validity = "INVALID"
            independent_review = "INVALID"
            blocking_reason = "缺少任务卡要求的产物: " + ", ".join(missing)
        elif workflow_invalid:
            reason = str(feedback.get("reason") or verdict.get("invalid_reason") or "工作流判定 INVALID")
            convergence_path = run_dir / "convergence.prop"
            convergence_text = convergence_path.read_text(encoding="utf-8", errors="replace") if convergence_path.is_file() else ""
            nonconvergence_confirmed = "未收敛" in reason and bool(
                re.search(r"Converged\s*:\s*No", convergence_text, re.I)
            )
            status = "INVALID"
            simulation_validity = "INVALID"
            evaluation_status = "INVALID"
            independent_review = "PASS" if nonconvergence_confirmed else "INVALID"
            blocking_reason = reason + ("；独立收敛文件已确认。" if nonconvergence_confirmed else "")
            reported_invalid_reasons = [reason]
            hard_failures = []
            if convergence_path.is_file():
                hashes[convergence_path.name] = _file_sha256(convergence_path)
        elif result.get("status") == "INVALID":
            status = "INVALID"
            simulation_validity = "INVALID"
            independent_review = "INVALID"
            blocking_reason = "; ".join(result.get("invalid_reasons") or [])
        else:
            status = "VALID_PASS" if result.get("status") == "PASS" else "VALID_FAIL"
            simulation_validity = "VALID"
            independent_review = "PASS"
            blocking_reason = "" if status == "VALID_PASS" else "有效仿真未满足全部硬指标；这是性能 FAIL，不是 INVALID。"
        benchmarks.append({
            "task_id": task_id,
            "run_dir": str(run_dir),
            "status": status,
            "simulation_validity": simulation_validity,
            "evaluation_status": evaluation_status,
            "touchstone_metric_status_before_validity_gate": result.get("status"),
            "independent_review": independent_review,
            "blocking_reason": blocking_reason,
            "invalid_reasons": reported_invalid_reasons,
            "hard_failures": hard_failures,
            "required_artifacts_missing": missing,
            "evidence_sha256": hashes,
            "data_validity": result.get("data_validity") or {},
        })
    counts = {name: sum(item["status"] == name for item in benchmarks)
              for name in ("VALID_PASS", "VALID_FAIL", "INVALID", "PENDING")}
    return {
        "schema": "simulation_validity.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_report": str(DEFAULT_OUT),
        "counts": counts,
        "benchmarks": benchmarks,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--validity-out", type=Path, default=DEFAULT_VALIDITY_OUT)
    args = parser.parse_args()
    report = evaluate_all(args.runs_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    validity = build_validity_report(report, args.runs_root)
    args.validity_out.parent.mkdir(parents=True, exist_ok=True)
    args.validity_out.write_text(
        json.dumps(validity, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for task_id, result in report["datasets"].items():
        print(f"{task_id}: {result['status']}")
        for name, metric in result["metrics"].items():
            print(
                f"  {name}: value={metric['value']} limit={metric['limit']} "
                f"status={metric['status']} reason={metric['reason']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
