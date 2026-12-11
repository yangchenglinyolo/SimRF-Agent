"""独立的 ADS 侧 Wilkinson 指标实现（第二套实现）。

刻意不 import ``emdesignarena.metrics``：HFSS 判据与 ADS 判据若共用同一段代码，
就无法发现实现错误。阈值只从冻结任务卡读取，公式在此重新实现。
"""

from __future__ import annotations

import cmath
import json
import math
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parents[2]
TASK_CARD = ROOT / "benchmarks" / "tasks" / "divider_3p5_wilkinson.json"

EPS = 1e-9
DB_FLOOR = -300.0
MIN_BAND_POINTS = 5


def load_task(path: Path | str = TASK_CARD) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def db20(value: complex) -> float:
    mag = abs(value)
    if mag <= 0.0 or not math.isfinite(mag):
        return DB_FLOOR
    return 20.0 * math.log10(mag)


def phase_deg(value: complex) -> float:
    return math.degrees(cmath.phase(value))


def wrap_180(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


class AdsMetricError(RuntimeError):
    """指标不可计算，对应任务级 INVALID。"""


def _band_values(
    points: Sequence[dict[str, Any]],
    f_lo: float,
    f_hi: float,
    value_fn: Callable[[dict[str, Any]], float],
) -> list[tuple[float, float]]:
    """取带内值并在边界补线性插值；点太少直接判 INVALID。"""
    values = [
        (p["freq_GHz"], value_fn(p))
        for p in points
        if f_lo - EPS <= p["freq_GHz"] <= f_hi + EPS
    ]
    for edge in (f_lo, f_hi):
        if not any(abs(f - edge) <= EPS for f, _ in values):
            values.append((edge, _interp(points, edge, value_fn)))
    values.sort(key=lambda item: item[0])
    if len(values) < MIN_BAND_POINTS:
        raise AdsMetricError(
            f"带内只有 {len(values)} 个有效点，至少需要 {MIN_BAND_POINTS}"
        )
    return values


def _interp(
    points: Sequence[dict[str, Any]], freq: float, value_fn: Callable[[dict[str, Any]], float]
) -> float:
    ordered = sorted(points, key=lambda p: p["freq_GHz"])
    if freq <= ordered[0]["freq_GHz"]:
        return value_fn(ordered[0])
    if freq >= ordered[-1]["freq_GHz"]:
        return value_fn(ordered[-1])
    for left, right in zip(ordered, ordered[1:]):
        if left["freq_GHz"] <= freq <= right["freq_GHz"]:
            span = right["freq_GHz"] - left["freq_GHz"]
            if span <= 0:
                return value_fn(left)
            t = (freq - left["freq_GHz"]) / span
            return value_fn(left) + t * (value_fn(right) - value_fn(left))
    return value_fn(ordered[-1])


def _max_with_freq(values: Sequence[tuple[float, float]]) -> tuple[float, float]:
    freq, value = max(values, key=lambda item: item[1])
    return value, freq


def _min_with_freq(values: Sequence[tuple[float, float]]) -> tuple[float, float]:
    freq, value = min(values, key=lambda item: item[1])
    return value, freq


def _criterion_crossing(
    near: tuple[float, float], far: tuple[float, float], level: float
) -> float:
    if abs(near[1] - far[1]) <= 1e-15:
        return far[0]
    t = (level - near[1]) / (far[1] - near[1])
    return near[0] + t * (far[0] - near[0])


def _criterion_bandwidth(
    points: Sequence[dict[str, Any]], threshold: float, center: float
) -> dict[str, Any]:
    values = [
        (p["freq_GHz"], min(-db20(p["s"][i][i]) for i in range(3))) for p in points
    ]
    center_index = min(range(len(values)), key=lambda i: abs(values[i][0] - center))
    if values[center_index][1] < threshold - EPS:
        raise AdsMetricError(
            f"中心频点 {values[center_index][0]:.6g} GHz 的全端口 RL "
            f"{values[center_index][1]:.3f} dB 未达到 {threshold} dB"
        )

    def scan(step: int) -> tuple[float, bool]:
        i = center_index
        while 0 <= i + step < len(values):
            near, far = values[i], values[i + step]
            if near[1] >= threshold - EPS and far[1] < threshold - EPS:
                return _criterion_crossing(near, far, threshold), False
            i += step
        return values[0][0] if step < 0 else values[-1][0], True

    f_low, low_limited = scan(-1)
    f_high, high_limited = scan(+1)
    if f_high <= f_low:
        raise AdsMetricError(f"带宽边缘非法: low={f_low}, high={f_high}")
    return {
        "f_low_GHz": f_low,
        "f_high_GHz": f_high,
        "fbw_pct": 2.0 * (f_high - f_low) / (f_high + f_low) * 100.0,
        "edge_limited": low_limited or high_limited,
    }


def evaluate_wilkinson(
    points: Sequence[dict[str, Any]], task: dict[str, Any] | None = None
) -> dict[str, Any]:
    """计算任务卡定义的全部指标，并给出 PASS/FAIL/INVALID。"""
    task = task or load_task()
    plan = task["frequency_plan"]
    band = plan["band_GHz"]
    center = plan["center_GHz"]
    limits = task["limits"]
    roles = task["roles"]
    eta = task["target_metrics"]["target_power_share"]

    result: dict[str, Any] = {
        "status": "INVALID",
        "reason": "",
        "metrics": {},
        "violations": [],
        "band_GHz": band,
        "center_GHz": center,
        "point_count": len(points),
    }
    if not points:
        result["reason"] = "没有可用的频点"
        return result

    def s(point: dict[str, Any], row: int, col: int) -> complex:
        return point["s"][row][col]

    try:
        # ---- 额外插损：10log10(eta/|S_out,1|^2)，取带内最差 ----
        excess_values = []
        for out, share in zip((1, 2), eta):
            values = _band_values(
                points, band[0], band[1], lambda p, out=out: 10.0 * math.log10(
                    share / (10.0 ** (db20(s(p, out, 0)) / 10.0))
                ),
            )
            excess_values.extend(values)
        excess_il, excess_f = _max_with_freq(excess_values)

        # ---- 回波损耗：三端口带内最差 ----
        rl_values = []
        rl_port = 0
        for port in range(3):
            values = _band_values(
                points, band[0], band[1], lambda p, port=port: -db20(s(p, port, port))
            )
            value, freq = _min_with_freq(values)
            if not rl_values or value < rl_values[0]:
                rl_values = [value, freq]
                rl_port = port
        return_loss = rl_values[0]
        rl_f = rl_values[1]

        # ---- 隔离度：两输出之间 ----
        iso_values = _band_values(
            points, band[0], band[1], lambda p: -db20(s(p, 1, 2))
        )
        isolation, iso_f = _min_with_freq(iso_values)
        # 全扫频隔离峰值位置用于策略定位臂长误差（可能落在带外）。
        iso_peak_f, iso_peak = max(
            ((p["freq_GHz"], -db20(s(p, 1, 2))) for p in points), key=lambda item: item[1]
        )

        # ---- 功分比误差 ----
        ratio_values = []
        for (freq, a), (_, b) in zip(
            _band_values(points, band[0], band[1], lambda p: db20(s(p, 1, 0))),
            _band_values(points, band[0], band[1], lambda p: db20(s(p, 2, 0))),
        ):
            ratio_values.append((freq, abs((a - b) - 10.0 * math.log10(eta[0] / eta[1]))))
        split_error, split_f = _max_with_freq(ratio_values)

        # ---- 相位不平衡（soft） ----
        phase_values = _band_values(
            points,
            band[0],
            band[1],
            lambda p: abs(wrap_180(phase_deg(s(p, 1, 0)) - phase_deg(s(p, 2, 0)))),
        )
        phase_imbalance, phase_f = _max_with_freq(phase_values)

        # ---- 带宽 ----
        threshold = float(task.get("fbw_criterion", {}).get("threshold_db", 10.0))
        bw = _criterion_bandwidth(points, threshold, center)
        if bw["edge_limited"] and bw["fbw_pct"] < limits["fbw_pct"] - EPS:
            raise AdsMetricError(
                f"带宽判据在仿真边界仍未跌破阈值，无法证明达到 {limits['fbw_pct']}%"
            )

        specs = {
            "excess_il_db": (excess_il, excess_f, "lower", [1, 2]),
            "return_loss_db": (return_loss, rl_f, "higher", [1, 2, 3]),
            "isolation_db": (isolation, iso_f, "higher", [2, 3]),
            "split_ratio_error_db": (split_error, split_f, "lower", [2, 3]),
            "phase_imbalance_deg": (phase_imbalance, phase_f, "lower", [2, 3]),
            "fbw_pct": (bw["fbw_pct"], center, "higher", []),
        }
        violations = []
        for name, (value, freq, direction, ports) in specs.items():
            limit = float(limits[name])
            passed = value <= limit + EPS if direction == "lower" else value >= limit - EPS
            result["metrics"][name] = {
                "value": round(value, 4),
                "limit": limit,
                "role": roles.get(name, "hard"),
                "direction": direction,
                "passed": bool(passed),
                "frequency_GHz": round(freq, 6),
                "ports": ports,
            }
            if not passed:
                violations.append({
                    "metric": name,
                    "observed": round(value, 4),
                    "limit": limit,
                    "violation": "above_limit" if direction == "lower" else "below_limit",
                    "frequency_GHz": round(freq, 6),
                    "ports": ports,
                    "role": roles.get(name, "hard"),
                })
        result["bandwidth"] = {
            "f_low_GHz": round(bw["f_low_GHz"], 6),
            "f_high_GHz": round(bw["f_high_GHz"], 6),
            "edge_limited": bw["edge_limited"],
        }
        result["nulls"] = {
            "isolation_peak_db": round(iso_peak, 3),
            "isolation_null_GHz": round(iso_peak_f, 6),
            # 峰值落在扫频边界说明真实零点可能在带外，策略不能用它做精确换算。
            "isolation_null_at_edge": bool(
                abs(iso_peak_f - points[0]["freq_GHz"]) <= 1e-9
                or abs(iso_peak_f - points[-1]["freq_GHz"]) <= 1e-9
            ),
        }
        result["violations"] = violations
        hard_fail = any(v["role"] == "hard" for v in violations)
        result["status"] = "FAIL" if hard_fail else "PASS"
        # 中心频点快照，供报告和预览使用
        at_center = min(points, key=lambda p: abs(p["freq_GHz"] - center))
        result["center_snapshot"] = {
            "freq_GHz": at_center["freq_GHz"],
            "S11_db": round(db20(s(at_center, 0, 0)), 3),
            "S21_db": round(db20(s(at_center, 1, 0)), 3),
            "S31_db": round(db20(s(at_center, 2, 0)), 3),
            "S23_db": round(db20(s(at_center, 1, 2)), 3),
            "phase21_deg": round(phase_deg(s(at_center, 1, 0)), 2),
            "phase31_deg": round(phase_deg(s(at_center, 2, 0)), 2),
        }
    except AdsMetricError as exc:
        result["status"] = "INVALID"
        result["reason"] = str(exc)
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        result["status"] = "INVALID"
        result["reason"] = f"指标计算异常: {type(exc).__name__}: {exc}"
    return result
