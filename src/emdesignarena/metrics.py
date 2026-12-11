"""RF 器件指标提取与任务判定的纯标准库参考实现。

设计目标
--------
1. 在启动 HFSS 之前，先用合成 S 参数把“口径”本身验证一遍：
   阈值边界、端口映射、频率插值、相位解缠、缺失状态、INVALID 与 FAIL 的区分。
2. 与 ``hub/standards/thresholds_v0.yaml`` 的 v0.1.1 口径保持一致；
   本模块只负责“怎么算”，阈值仍然由冻结后的任务卡提供。
3. 不依赖 numpy / scipy，避免评测环境装依赖；HFSS 导出的 Touchstone
   由 ``touchstone.py`` 解析后送入同一套函数。

状态语义
--------
- PASS：数据有效，且全部 hard 指标满足。
- FAIL：数据有效，但至少一个 hard 指标违反阈值。
- INVALID：无法形成可信判定（求解未收敛、端口/状态缺失、频率点不足、
  出现 NaN、3 dB 交叉点不存在、通带超出仿真范围等）。
  INVALID 不是性能失败，也不得计入 Pass；任务级和套件级都要单独计数。

任务级与套件级
--------------
- 单个 task_id 内：频率 → 端口 → 状态 → 同任务重复试验，逐级取 worst。
- 不同 task_id 之间：各自独立 Pass/Fail，只统计成功率，绝不跨任务取 worst。
- 同一 task_id 的重复试验（网格/材料角/制造偏差）才允许取 worst。
"""

from __future__ import annotations

import cmath
import functools
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Iterable, Sequence


# 浮点比较容差。只用于吸收插值和 log10 的舍入误差，
# 不允许把明显违反阈值的值“擦边”判过。
EPS = 1e-9

# 幅度低于该值时不再继续取 log，避免 -inf 污染 JSON。
DB_FLOOR = -300.0

# 通带/阻带最少频率点数。点太少时插值不可信，直接判 INVALID。
MIN_BAND_POINTS = 5
MIN_STOPBAND_POINTS = 3

# 同一区间内允许的最大相邻频点间隔相对中位间隔的倍数。
# HFSS 的线性扫频通常远小于该值；只有明显的“稀疏采样”才会触发。
MAX_GAP_RATIO = 5.0


class Status(str, Enum):
    """任务/指标状态。INVALID 必须与 FAIL 分开统计。"""

    PASS = "PASS"
    FAIL = "FAIL"
    INVALID = "INVALID"


class MetricError(Exception):
    """指标无法可信计算时抛出；调用方据此生成 INVALID，而不是 FAIL。"""

    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.code = code
        self.details = details


@dataclass(frozen=True)
class SPoint:
    """单个频点的 S 参数矩阵，``s[row][col]`` 对应 S(row+1, col+1)。"""

    freq_ghz: float
    s: tuple[tuple[complex, ...], ...]


@dataclass
class Dataset:
    """一个状态下的频率扫描结果。"""

    points: list[SPoint]
    ports: int
    state: str = "nominal"
    solver_valid: bool = True
    solver_message: str = ""
    source: str = "synthetic"

    def frequencies(self) -> list[float]:
        return [p.freq_ghz for p in self.points]


@dataclass
class MetricResult:
    metric: str
    value: float | bool | None
    limit: float | bool | None
    direction: str
    role: str
    status: Status
    reason: str
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "metric": self.metric,
            "value": _json_safe(self.value),
            "limit": _json_safe(self.limit),
            "direction": self.direction,
            "role": self.role,
            "status": self.status.value,
            "reason": self.reason,
            "details": _json_safe(self.details),
        }


@dataclass
class TaskResult:
    task_id: str
    device: str
    status: Status
    metrics: list[MetricResult]
    invalid_reasons: list[str] = field(default_factory=list)
    hard_failures: list[str] = field(default_factory=list)
    soft_failures: list[str] = field(default_factory=list)
    trial_results: list["TaskResult"] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "device": self.device,
            "status": self.status.value,
            "hard_failures": self.hard_failures,
            "soft_failures": self.soft_failures,
            "invalid_reasons": self.invalid_reasons,
            "metrics": [m.to_dict() for m in self.metrics],
            "trial_results": [t.to_dict() for t in self.trial_results],
        }


# ---------------------------------------------------------------------------
# 指标方向：定义在代码里，避免任务卡重复写；阈值和 role 仍由任务卡冻结。
# ---------------------------------------------------------------------------
LOWER_IS_BETTER = {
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
}
HIGHER_IS_BETTER = {
    "bw_3db_pct",
    "passband_rl_min_db",
    "stopband_attenuation_min_db",
    "band_count",
    "return_loss_db",
    "isolation_db",
    "fbw_pct",
    "directivity_db",
    "phase_range_deg",
    "phase_bits_min",
    "phase_states_min",
    "harmonic_suppression_db",
}
EXACT = {"phase_control_continuity"}

METRIC_DIRECTIONS = {
    **{m: "lower_is_better" for m in LOWER_IS_BETTER},
    **{m: "higher_is_better" for m in HIGHER_IS_BETTER},
    **{m: "exact" for m in EXACT},
}


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def db20(z: complex) -> float:
    """复数幅度的 dB 表示；幅值过小时截断，避免 -inf。"""
    mag = abs(z)
    if mag <= 0.0 or not math.isfinite(mag):
        return DB_FLOOR
    return 20.0 * math.log10(mag)


def phase_deg(z: complex) -> float:
    return math.degrees(cmath.phase(z))


def wrap_180(value: float) -> float:
    """把角度折叠到 [-180, 180)；恰好 180 会落到 -180。"""
    if not math.isfinite(value):
        raise MetricError("non_finite_phase", f"相位不是有限值: {value!r}")
    return (value + 180.0) % 360.0 - 180.0


def _finite_complex(z: complex) -> bool:
    return math.isfinite(z.real) and math.isfinite(z.imag)


def _median(values: Sequence[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _json_safe(value):
    """把 NaN/Inf 和 bool 转成 JSON 可序列化的形式。"""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def validate_dataset(ds: Dataset, expected_ports: int | None = None) -> None:
    """在算任何指标之前检查数据有效性；失败一律 INVALID。"""
    if not ds.solver_valid:
        raise MetricError(
            "solver_not_converged",
            f"求解器报告无效: {ds.solver_message or 'no detail'}",
        )
    if expected_ports is not None and ds.ports != expected_ports:
        raise MetricError(
            "port_count_mismatch",
            f"端口数 {ds.ports} != 任务要求 {expected_ports}",
        )
    if len(ds.points) < 3:
        raise MetricError(
            "insufficient_frequency_points",
            f"频率点只有 {len(ds.points)} 个，至少需要 3 个",
        )
    freqs = ds.frequencies()
    for f in freqs:
        if not math.isfinite(f):
            raise MetricError("non_finite_frequency", f"频率不是有限值: {f!r}")
    for a, b in zip(freqs, freqs[1:]):
        if b <= a:
            raise MetricError(
                "frequency_not_monotonic",
                f"频率未严格递增: {a} -> {b}",
            )
    for p in ds.points:
        if len(p.s) != ds.ports or any(len(row) != ds.ports for row in p.s):
            raise MetricError(
                "s_matrix_shape_mismatch",
                f"{p.freq_ghz} GHz 的 S 矩阵维度与端口数 {ds.ports} 不一致",
            )
        for row in p.s:
            for z in row:
                if not _finite_complex(z):
                    raise MetricError(
                        "non_finite_s_parameter",
                        f"{p.freq_ghz} GHz 出现 NaN/Inf S 参数",
                    )


def _interp_db(points: Sequence[SPoint], freq: float, value_fn: Callable[[SPoint], float]) -> float:
    """对 dB 类标量做线性插值；只用于幅度，不用于原始相位。"""
    if freq < points[0].freq_ghz - EPS or freq > points[-1].freq_ghz + EPS:
        raise MetricError(
            "frequency_out_of_range",
            f"{freq} GHz 超出仿真范围 "
            f"[{points[0].freq_ghz}, {points[-1].freq_ghz}]",
        )
    for i, p in enumerate(points):
        if abs(p.freq_ghz - freq) <= EPS:
            return value_fn(p)
        if p.freq_ghz > freq:
            if i == 0:
                break
            a = points[i - 1]
            b = p
            va = value_fn(a)
            vb = value_fn(b)
            t = (freq - a.freq_ghz) / (b.freq_ghz - a.freq_ghz)
            return va + t * (vb - va)
    return value_fn(points[-1])


def _points_in_band(
    points: Sequence[SPoint],
    f_lo: float,
    f_hi: float,
    min_points: int,
    band_name: str,
) -> list[SPoint]:
    """只取原始频点，不做相位插值。

    相位在 ±180° 附近不能按度数线性插值，否则 +179° 与 -179° 会被
    错误地插成 0°。耦合器/功分器的相位不平衡因此只在实际频点上评价。
    """
    if f_lo >= f_hi:
        raise MetricError("invalid_band", f"{band_name} 区间非法: [{f_lo}, {f_hi}]")
    selected = [p for p in points if f_lo - EPS <= p.freq_ghz <= f_hi + EPS]
    if len(selected) < min_points:
        raise MetricError(
            "insufficient_frequency_sampling",
            f"{band_name} 内只有 {len(selected)} 个原始频点，至少需要 {min_points}",
        )
    if len(selected) >= 3:
        gaps = [b.freq_ghz - a.freq_ghz for a, b in zip(selected, selected[1:])]
        median_gap = _median(gaps)
        if median_gap > 0 and max(gaps) > MAX_GAP_RATIO * median_gap + EPS:
            raise MetricError(
                "frequency_grid_gap",
                f"{band_name} 内相邻频点间隔异常: max={max(gaps):.6g} GHz, "
                f"median={median_gap:.6g} GHz",
            )
    return selected


def _band_values(
    points: Sequence[SPoint],
    f_lo: float,
    f_hi: float,
    value_fn: Callable[[SPoint], float],
    min_points: int,
    band_name: str,
) -> list[tuple[float, float]]:
    """返回区间内的 (freq, value)，并在两端补插值点。

    这样通带/阻带边界不会因为扫频点刚好没落在边界上而被漏掉。
    点太少或区间内出现异常大空隙时判 INVALID。
    """
    if not (math.isfinite(f_lo) and math.isfinite(f_hi)) or f_hi <= f_lo:
        raise MetricError("invalid_band", f"{band_name} 区间非法: [{f_lo}, {f_hi}]")

    data_lo = points[0].freq_ghz
    data_hi = points[-1].freq_ghz
    if f_lo < data_lo - EPS or f_hi > data_hi + EPS:
        raise MetricError(
            "band_outside_simulation",
            f"{band_name} [{f_lo}, {f_hi}] 超出仿真范围 [{data_lo}, {data_hi}]",
        )

    values: list[tuple[float, float]] = []
    for p in points:
        if f_lo - EPS <= p.freq_ghz <= f_hi + EPS:
            values.append((p.freq_ghz, value_fn(p)))

    has_lo = any(abs(f - f_lo) <= EPS for f, _ in values)
    has_hi = any(abs(f - f_hi) <= EPS for f, _ in values)
    if not has_lo:
        values.append((f_lo, _interp_db(points, f_lo, value_fn)))
    if not has_hi:
        values.append((f_hi, _interp_db(points, f_hi, value_fn)))

    values.sort(key=lambda item: item[0])
    if len(values) < min_points:
        raise MetricError(
            "insufficient_frequency_sampling",
            f"{band_name} 内只有 {len(values)} 个有效点，至少需要 {min_points}",
        )

    if len(values) >= 3:
        gaps = [b[0] - a[0] for a, b in zip(values, values[1:])]
        median_gap = _median(gaps)
        if median_gap > 0 and max(gaps) > MAX_GAP_RATIO * median_gap + EPS:
            raise MetricError(
                "frequency_grid_gap",
                f"{band_name} 内相邻频点间隔异常: max={max(gaps):.6g} GHz, "
                f"median={median_gap:.6g} GHz",
            )
    return values


def _extract_crossing(
    values: Sequence[tuple[float, float]],
    start: int,
    step: int,
    level: float,
) -> float | None:
    """从峰值出发向一侧找 level 交叉点；线性插值，不要求点正好落在 -3 dB。"""
    i = start
    while 0 <= i + step < len(values):
        near = values[i]
        far = values[i + step]
        # near 更靠近峰值，far 更远；当 far 跌破 level 时，交叉点在两者之间。
        if far[1] <= level <= near[1]:
            if abs(near[1] - far[1]) <= 1e-15:
                return far[0]
            t = (level - near[1]) / (far[1] - near[1])
            return near[0] + t * (far[0] - near[0])
        i += step
    return None


def extract_3db_bandwidth(points: Sequence[SPoint]) -> dict:
    """从 |S21| 峰值下降 3 dB 提取实际带宽。

    注意：这里只看 S21，不与通带 IL 共用区间；找不到两侧交叉点就是 INVALID，
    不能把“没降下去”误判成窄带失败。
    """
    values = [(p.freq_ghz, db20(p.s[1][0])) for p in points]
    peak_index = max(range(len(values)), key=lambda i: values[i][1])
    peak_db = values[peak_index][1]
    level = peak_db - 3.0

    f_low = _extract_crossing(values, peak_index, -1, level)
    f_high = _extract_crossing(values, peak_index, +1, level)
    if f_low is None or f_high is None:
        raise MetricError(
            "no_3db_crossing",
            "在仿真频率范围内找不到 |S21| 峰值两侧的 -3 dB 交叉点",
            peak_db=peak_db,
            level_db=level,
        )
    if f_high <= f_low:
        raise MetricError(
            "invalid_3db_band",
            f"3 dB 带宽边缘非法: low={f_low}, high={f_high}",
        )
    fbw = 2.0 * (f_high - f_low) / (f_high + f_low) * 100.0
    return {
        "f_low_GHz": f_low,
        "f_high_GHz": f_high,
        "fbw_pct": fbw,
        "peak_db": peak_db,
        "level_db": level,
    }


def _meets(value: float, threshold: float, higher_is_better: bool) -> bool:
    if higher_is_better:
        return value >= threshold - EPS
    return value <= threshold + EPS


def _criterion_crossing(
    inside: tuple[float, float],
    outside: tuple[float, float],
    threshold: float,
) -> float:
    """在“达标点”和“不达标点”之间线性插值出阈值频点。"""
    if abs(inside[1] - outside[1]) <= 1e-15:
        return outside[0]
    t = (threshold - outside[1]) / (inside[1] - outside[1])
    t = min(1.0, max(0.0, t))
    return outside[0] + t * (inside[0] - outside[0])


def extract_criterion_bandwidth(
    points: Sequence[SPoint],
    value_fn: Callable[[SPoint], float],
    threshold: float,
    center_ghz: float,
    higher_is_better: bool = True,
) -> dict:
    """按任务卡给定的判据（如全端口 RL >= 10 dB）提取连续带宽。

    如果判据一直到仿真边界都成立，则返回 ``edge_limited=True``；
    调用方可据此决定“带宽至少是多少”，而不是凭空外推。
    """
    values = [(p.freq_ghz, value_fn(p)) for p in points]
    center_index = min(range(len(values)), key=lambda i: abs(values[i][0] - center_ghz))
    if not _meets(values[center_index][1], threshold, higher_is_better):
        raise MetricError(
            "center_does_not_meet_bandwidth_criterion",
            f"中心频点 {values[center_index][0]} GHz 不满足带宽判据 "
            f"{value_fn.__name__ if hasattr(value_fn, '__name__') else 'criterion'} "
            f"{'≥' if higher_is_better else '≤'} {threshold}",
        )

    def scan(step: int) -> tuple[float, bool]:
        i = center_index
        while 0 <= i + step < len(values):
            near = values[i]
            far = values[i + step]
            near_ok = _meets(near[1], threshold, higher_is_better)
            far_ok = _meets(far[1], threshold, higher_is_better)
            if near_ok and not far_ok:
                return _criterion_crossing(near, far, threshold), False
            i += step
        return values[0][0] if step < 0 else values[-1][0], True

    f_low, low_limited = scan(-1)
    f_high, high_limited = scan(+1)
    if f_high <= f_low:
        raise MetricError(
            "invalid_bandwidth_band",
            f"带宽边缘非法: low={f_low}, high={f_high}",
        )
    fbw = 2.0 * (f_high - f_low) / (f_high + f_low) * 100.0
    return {
        "f_low_GHz": f_low,
        "f_high_GHz": f_high,
        "fbw_pct": fbw,
        "edge_limited": low_limited or high_limited,
        "low_edge_limited": low_limited,
        "high_edge_limited": high_limited,
    }


def judge(value: float | bool, limit: float | bool, direction: str) -> bool:
    """阈值比较：边界值算通过（闭区间），浮点误差用 EPS 吸收。"""
    if direction == "lower_is_better":
        return float(value) <= float(limit) + EPS
    if direction == "higher_is_better":
        return float(value) >= float(limit) - EPS
    if direction == "exact":
        if isinstance(limit, bool):
            return bool(value) is limit
        return abs(float(value) - float(limit)) <= EPS
    raise MetricError("unknown_direction", f"未知指标方向: {direction}")


def _metric_result(
    task: dict,
    name: str,
    value_fn: Callable[[], float | bool],
    details: dict | None = None,
) -> MetricResult:
    """计算单个指标并给出 PASS/FAIL/INVALID；计算失败不冒充性能失败。"""
    limit = task.get("limits", {}).get(name)
    role = task.get("roles", {}).get(name, "hard")
    direction = METRIC_DIRECTIONS.get(name)
    if direction is None:
        raise MetricError("unknown_metric", f"没有为指标 {name} 定义方向")
    if limit is None:
        return MetricResult(
            metric=name,
            value=None,
            limit=None,
            direction=direction,
            role=role,
            status=Status.INVALID,
            reason="missing_limit_in_task_card",
        )

    try:
        value = value_fn()
    except MetricError as exc:
        return MetricResult(
            metric=name,
            value=None,
            limit=limit,
            direction=direction,
            role=role,
            status=Status.INVALID,
            reason=exc.code,
            details={"message": str(exc), **exc.details},
        )

    ok = judge(value, limit, direction)
    return MetricResult(
        metric=name,
        value=value,
        limit=limit,
        direction=direction,
        role=role,
        status=Status.PASS if ok else Status.FAIL,
        reason="within_limit" if ok else "limit_violated",
        details=details or {},
    )


def _build_task_result(task: dict, metrics: list[MetricResult]) -> TaskResult:
    invalid = [m for m in metrics if m.status is Status.INVALID]
    hard_failures = [
        m.metric for m in metrics if m.role == "hard" and m.status is Status.FAIL
    ]
    soft_failures = [
        m.metric for m in metrics if m.role in ("soft", "record") and m.status is Status.FAIL
    ]
    invalid_reasons = [f"{m.metric}: {m.reason}" for m in invalid]

    if invalid:
        # 只要有一个指标无法可信计算，任务就是 INVALID。
        # 此时其余指标即使超限也不算性能失败，避免 INVALID 被误读成 FAIL。
        status = Status.INVALID
        hard_failures = []
        soft_failures = []
    elif hard_failures:
        status = Status.FAIL
    else:
        status = Status.PASS

    return TaskResult(
        task_id=task.get("task_id", "unknown"),
        device=task.get("device", "unknown"),
        status=status,
        metrics=metrics,
        invalid_reasons=invalid_reasons,
        hard_failures=hard_failures,
        soft_failures=soft_failures,
    )


def _invalid_task_result(task: dict, exc: MetricError) -> TaskResult:
    metric = MetricResult(
        metric="dataset_validation",
        value=None,
        limit=None,
        direction="exact",
        role="hard",
        status=Status.INVALID,
        reason=exc.code,
        details={"message": str(exc), **exc.details},
    )
    return TaskResult(
        task_id=task.get("task_id", "unknown"),
        device=task.get("device", "unknown"),
        status=Status.INVALID,
        metrics=[metric],
        invalid_reasons=[f"dataset_validation: {exc.code}"],
    )


def _invalid_on_metric_error(evaluate):
    """把“无法可信计算”的异常收敛为 INVALID，而不是让调用方误当 FAIL。

    数据集校验、缺失状态、频率网格不一致等错误发生在指标计算之前，
    不属于器件性能差；公开评价函数必须返回 INVALID TaskResult。
    """

    @functools.wraps(evaluate)
    def wrapper(task: dict, data):
        try:
            return evaluate(task, data)
        except MetricError as exc:
            return _invalid_task_result(task, exc)

    return wrapper


# ---------------------------------------------------------------------------
# 滤波器
# ---------------------------------------------------------------------------
def _group_delay_variation_ns(
    points: Sequence[SPoint],
    f_lo: float,
    f_hi: float,
) -> float:
    """通带内群时延波动；先解缠相位，再用相邻点差分近似 -dφ/dω。"""
    freqs = [p.freq_ghz for p in points]
    phases = [phase_deg(p.s[1][0]) for p in points]

    unwrapped = [phases[0]]
    for ph in phases[1:]:
        unwrapped.append(unwrapped[-1] + wrap_180(ph - unwrapped[-1]))

    taus: list[float] = []
    for i in range(len(freqs) - 1):
        f1, f2 = freqs[i], freqs[i + 1]
        if f1 < f_lo - EPS or f2 > f_hi + EPS:
            continue
        df = f2 - f1
        if df <= 0:
            continue
        dphi_rad = math.radians(unwrapped[i + 1] - unwrapped[i])
        # τ(ns) = -Δφ(rad) / (2π · Δf(GHz))
        taus.append(-dphi_rad / (2.0 * math.pi * df))

    if len(taus) < 2:
        raise MetricError(
            "insufficient_points_for_group_delay",
            "通带内有效频点不足，无法计算群时延波动",
        )
    return max(taus) - min(taus)


@_invalid_on_metric_error
def evaluate_filter(task: dict, ds: Dataset) -> TaskResult:
    validate_dataset(ds, expected_ports=2)

    plan = task["frequency_plan"]
    passbands: list[list[float]] = plan.get("bands_GHz") or [plan["passband_GHz"]]
    stopbands: list[list[float]] = plan.get("stopbands_GHz") or []
    subtype = task.get("subtype", "single_band")
    metrics: list[MetricResult] = []

    s21_db = lambda p: db20(p.s[1][0])
    il_db = lambda p: -db20(p.s[1][0])
    rl_port = lambda port: (lambda p: -db20(p.s[port][port]))

    # 中心频率：单频任务用任务卡中心；多频任务逐带用带中心，取最差。
    def center_error() -> float:
        errors = []
        for band in passbands:
            band_center = 0.5 * (band[0] + band[1])
            vals = _band_values(ds.points, band[0], band[1], s21_db, MIN_BAND_POINTS, "passband")
            peak_freq = max(vals, key=lambda item: item[1])[0]
            errors.append(abs(peak_freq - band_center) / band_center * 100.0)
        return max(errors)

    metrics.append(_metric_result(task, "center_freq_error_pct", center_error))

    # 3 dB 带宽：只对 single_band 定义；multi_band 的 bw_3db 在 v0.1.1 中降为 soft。
    if "bw_3db_pct" in task.get("limits", {}) and subtype == "single_band":
        def bw_metric() -> float:
            bw = extract_3db_bandwidth(ds.points)
            band = passbands[0]
            if band[0] < bw["f_low_GHz"] - 1e-6 or band[1] > bw["f_high_GHz"] + 1e-6:
                raise MetricError(
                    "passband_not_subset_of_3db_band",
                    f"通带 {band} 不是 3 dB 带 "
                    f"[{bw['f_low_GHz']:.6g}, {bw['f_high_GHz']:.6g}] 的子集",
                )
            return bw["fbw_pct"]

        metrics.append(
            _metric_result(task, "bw_3db_pct", bw_metric, {"definition": "S21 peak -3 dB, linear dB interpolation"})
        )
    elif "bw_3db_pct" in task.get("limits", {}):
        # 多频任务不把全局 3 dB 带当作单带指标；任务卡应显式提供逐带评估。
        metrics.append(
            _metric_result(
                task,
                "bw_3db_pct",
                lambda: (_ for _ in ()).throw(
                    MetricError("multi_band_bw_requires_per_band_rule", "多频 3 dB 带宽需要逐带规则")
                ),
            )
        )

    # 通带 IL / 纹波：只在任务卡通带内评价，边界用插值补齐。
    def il_values() -> list[tuple[float, float]]:
        merged: list[tuple[float, float]] = []
        for band in passbands:
            merged.extend(
                _band_values(ds.points, band[0], band[1], il_db, MIN_BAND_POINTS, "passband")
            )
        return merged

    metrics.append(
        _metric_result(task, "passband_il_max_db", lambda: max(v for _, v in il_values()))
    )
    if "passband_ripple_db" in task.get("limits", {}):
        metrics.append(
            _metric_result(
                task,
                "passband_ripple_db",
                lambda: max(v for _, v in il_values()) - min(v for _, v in il_values()),
            )
        )

    # 回波损耗：S11/S22 分别取带内最差，再对端口取 worst。
    def worst_rl() -> float:
        per_port = []
        for port in (0, 1):
            per_port.append(
                min(
                    v
                    for band in passbands
                    for _, v in _band_values(
                        ds.points, band[0], band[1], rl_port(port), MIN_BAND_POINTS, "passband"
                    )
                )
            )
        return min(per_port)

    metrics.append(_metric_result(task, "passband_rl_min_db", worst_rl))

    # 阻带：低频/高频分别算最小抑制，再取最差。任务卡没给阻带则不评价。
    if stopbands:
        def worst_stopband() -> float:
            per_range = []
            for band in stopbands:
                per_range.append(
                    min(
                        v
                        for _, v in _band_values(
                            ds.points,
                            band[0],
                            band[1],
                            il_db,
                            MIN_STOPBAND_POINTS,
                            "stopband",
                        )
                    )
                )
            return min(per_range)

        metrics.append(
            _metric_result(task, "stopband_attenuation_min_db", worst_stopband)
        )

    if "group_delay_variation_ns" in task.get("limits", {}):
        metrics.append(
            _metric_result(
                task,
                "group_delay_variation_ns",
                lambda: max(
                    _group_delay_variation_ns(ds.points, band[0], band[1])
                    for band in passbands
                ),
            )
        )

    if subtype == "multi_band" and "band_count" in task.get("limits", {}):
        metrics.append(
            _metric_result(
                task,
                "band_count",
                lambda: len(plan.get("bands_GHz", [])),
            )
        )

    return _build_task_result(task, metrics)


# ---------------------------------------------------------------------------
# 电桥 / 耦合器
# ---------------------------------------------------------------------------
def _one_based(value: int) -> int:
    return int(value) - 1


def _coupler_isolation_pairs(task: dict) -> list[tuple[int, int]]:
    roles = task.get("port_roles", {})
    pairs = roles.get("isolation_pairs")
    if pairs:
        return [(_one_based(a), _one_based(b)) for a, b in pairs]
    # 兼容只给 isolation_ports 的任务卡：输入-隔离端口，以及两输出之间。
    input_port = _one_based(roles["input_port"])
    outputs = [_one_based(p) for p in roles["output_ports"]]
    result = [(_one_based(p), input_port) for p in roles.get("isolation_ports", [])]
    if len(outputs) == 2:
        result.append((outputs[0], outputs[1]))
    return result


def _check_fbw_edge(fbw: dict, task: dict, metric_name: str) -> float:
    """带宽判据扫到仿真边界时，只有已覆盖宽度达到要求才算可信。"""
    limit = task.get("limits", {}).get(metric_name)
    if fbw.get("edge_limited") and limit is not None and fbw["fbw_pct"] < float(limit) - EPS:
        raise MetricError(
            "bandwidth_edge_not_resolved",
            f"带宽判据在仿真边界仍未跌破阈值，无法证明达到 {limit}%",
            fbw_pct=fbw["fbw_pct"],
        )
    return fbw["fbw_pct"]


@_invalid_on_metric_error
def evaluate_coupler(task: dict, ds: Dataset) -> TaskResult:
    validate_dataset(ds, expected_ports=4)

    plan = task["frequency_plan"]
    band = plan["band_GHz"]
    center = plan.get("center_GHz", 0.5 * (band[0] + band[1]))
    roles = task["port_roles"]
    input_port = _one_based(roles["input_port"])
    outputs = [_one_based(p) for p in roles["output_ports"]]
    isolation_pairs = _coupler_isolation_pairs(task)
    targets = task.get("target_metrics", {})
    coupling_target = float(targets["coupling_db"])
    phase_target = float(targets.get("phase_target_deg", 90.0))
    subtype = task.get("subtype", "single_band")

    s = lambda r, c: (lambda p: db20(p.s[r][c]))
    band_vals = lambda fn, min_points=MIN_BAND_POINTS, name="band": _band_values(
        ds.points, band[0], band[1], fn, min_points, name
    )

    metrics: list[MetricResult] = []

    def coupling_error() -> float:
        return max(
            abs(v - coupling_target)
            for out in outputs
            for _, v in band_vals(s(out, input_port))
        )

    metrics.append(_metric_result(task, "coupling_error_db", coupling_error))

    metrics.append(
        _metric_result(
            task,
            "return_loss_db",
            lambda: min(
                v
                for port in range(4)
                for _, v in band_vals(lambda p, port=port: -db20(p.s[port][port]))
            ),
        )
    )

    metrics.append(
        _metric_result(
            task,
            "isolation_db",
            lambda: min(
                v
                for a, b in isolation_pairs
                for _, v in band_vals(lambda p, a=a, b=b: -db20(p.s[a][b]))
            ),
        )
    )

    def amplitude_imbalance() -> float:
        a, b = outputs[0], outputs[1]
        return max(
            abs(va - vb)
            for (_, va), (_, vb) in zip(
                band_vals(s(a, input_port)), band_vals(s(b, input_port))
            )
        )

    metrics.append(_metric_result(task, "amplitude_imbalance_db", amplitude_imbalance))

    def phase_imbalance() -> float:
        a, b = outputs[0], outputs[1]
        selected = _points_in_band(
            ds.points, band[0], band[1], MIN_BAND_POINTS, "band"
        )
        return max(
            abs(
                wrap_180(
                    phase_deg(p.s[a][input_port])
                    - phase_deg(p.s[b][input_port])
                    - phase_target
                )
            )
            for p in selected
        )

    metrics.append(_metric_result(task, "phase_imbalance_deg", phase_imbalance))

    if subtype in ("single_band", "wideband") and "fbw_pct" in task.get("limits", {}):
        criterion = task.get("fbw_criterion", {})
        threshold = float(criterion.get("threshold_db", 10.0))

        def fbw_value() -> float:
            def worst_rl(p: SPoint) -> float:
                return min(-db20(p.s[i][i]) for i in range(4))

            fbw = extract_criterion_bandwidth(
                ds.points, worst_rl, threshold, center, higher_is_better=True
            )
            return _check_fbw_edge(fbw, task, "fbw_pct")

        metrics.append(_metric_result(task, "fbw_pct", fbw_value))

    if "directivity_db" in task.get("limits", {}) and isolation_pairs:
        def directivity() -> float:
            center_point = min(ds.points, key=lambda p: abs(p.freq_ghz - center))
            values = []
            for out in outputs:
                coupling_db = -db20(center_point.s[out][input_port])
                for a, b in isolation_pairs:
                    isolation_db = min(-db20(p.s[a][b]) for p in ds.points)
                    values.append(isolation_db - coupling_db)
            return min(values)

        metrics.append(_metric_result(task, "directivity_db", directivity))

    if subtype == "multi_band" and "band_count" in task.get("limits", {}):
        metrics.append(
            _metric_result(task, "band_count", lambda: len(plan.get("bands_GHz", [])))
        )

    return _build_task_result(task, metrics)


# ---------------------------------------------------------------------------
# 移相器（多状态）
# ---------------------------------------------------------------------------
def _state_phase_metrics(
    states: dict[str, Dataset],
    declared: list[str],
    reference: str,
    targets: dict[str, float],
    evaluation_band: tuple[float, float],
) -> dict[str, list[float]]:
    """只在实际评价频带内逐频点计算相移范围、RMS、IL 与回波损耗。

    ``evaluation_band`` 与仿真的原始扫描范围是两件事：扫描范围可以在评价带
    两侧留余量，但相移/RMS/IL/RL 不得把余量频段算进判定。
    """
    if reference not in states:
        raise MetricError("missing_reference_state", f"缺少参考态 {reference}")
    for name in declared:
        if name not in states:
            raise MetricError("missing_state", f"缺少控制状态 {name}")
        validate_dataset(states[name], expected_ports=2)

    ref_freqs = states[reference].frequencies()
    for name in declared:
        freqs = states[name].frequencies()
        if len(freqs) != len(ref_freqs) or any(
            abs(a - b) > 1e-9 for a, b in zip(freqs, ref_freqs)
        ):
            raise MetricError(
                "state_frequency_grid_mismatch",
                f"状态 {name} 的频率网格与参考态不一致",
            )

    # 相位指标只使用原始频点，不在评价带边缘做相位插值。
    band_points = _points_in_band(
        states[reference].points,
        float(evaluation_band[0]),
        float(evaluation_band[1]),
        MIN_BAND_POINTS,
        "evaluation_band",
    )
    band_freqs = {p.freq_ghz for p in band_points}
    indices = [i for i, p in enumerate(ref_freqs) if p in band_freqs]
    if not indices:
        raise MetricError(
            "insufficient_frequency_sampling",
            f"评价带 {evaluation_band} 内没有可用频点",
        )

    ordered = sorted(declared, key=lambda name: targets.get(name, 0.0))
    ranges: list[float] = []
    rms_values: list[float] = []
    mean_il: list[float] = []
    il_range: list[float] = []
    rl_values: list[float] = []
    unwrapped_by_frequency: list[list[float]] = []

    for idx in indices:
        ref_phase = phase_deg(states[reference].points[idx].s[1][0])
        deltas = {
            name: wrap_180(phase_deg(states[name].points[idx].s[1][0]) - ref_phase)
            for name in declared
        }

        # 按目标相位顺序解缠；不能简单按状态编号，否则 0/170/190 会被折叠。
        unwrapped: list[float] = []
        prev = None
        for name in ordered:
            d = deltas[name]
            u = d if prev is None else prev + wrap_180(d - prev)
            unwrapped.append(u)
            prev = u
        ranges.append(max(unwrapped) - min(unwrapped))
        unwrapped_by_frequency.append(unwrapped)

        errs = [
            wrap_180(deltas[name] - targets[name]) ** 2
            for name in declared
        ]
        rms_values.append(math.sqrt(sum(errs) / len(errs)))

        il = [-db20(states[name].points[idx].s[1][0]) for name in declared]
        mean_il.append(sum(il) / len(il))
        il_range.append(max(il) - min(il))

        per_state_rl = []
        for name in declared:
            p = states[name].points[idx]
            per_state_rl.extend([-db20(p.s[0][0]), -db20(p.s[1][1])])
        rl_values.append(min(per_state_rl))

    return {
        "phase_range_deg": ranges,
        "rms_phase_error_deg": rms_values,
        "mean_il_db": mean_il,
        "il_variation_db": il_range,
        "return_loss_db": rl_values,
        "unwrapped_by_frequency": unwrapped_by_frequency,
    }


@_invalid_on_metric_error
def evaluate_phase_shifter(task: dict, states: dict[str, Dataset]) -> TaskResult:
    targets_meta = task.get("target_metrics", {})
    declared = list(targets_meta.get("states", []))
    targets = {k: float(v) for k, v in targets_meta.get("phase_target_deg", {}).items()}
    # 参考态必须在任务卡中冻结；缺失或指向未声明状态都是 INVALID，
    # 不能在评测阶段静默改选别的状态，否则不同任务的 RMS 不再可比。
    reference = task.get("reference_state")

    if not declared:
        raise MetricError("missing_state_list", "任务卡没有冻结控制状态列表")
    if set(declared) != set(targets):
        raise MetricError(
            "target_phase_mismatch",
            "状态列表与目标相位字典不一致",
        )
    if not reference:
        raise MetricError("missing_reference_state", "任务卡未冻结 reference_state")
    if reference not in declared:
        raise MetricError(
            "reference_state_not_declared",
            f"reference_state={reference} 不在声明状态 {declared} 中",
        )

    plan = task["frequency_plan"]
    evaluation_band = plan.get("evaluation_band_GHz")
    if not evaluation_band or len(evaluation_band) != 2:
        raise MetricError(
            "missing_evaluation_band",
            "移相器任务卡必须冻结 evaluation_band_GHz，不能退回 passband 或全扫描",
        )
    eval_lo, eval_hi = float(evaluation_band[0]), float(evaluation_band[1])
    simulation = plan.get("simulation_GHz")
    if simulation and (eval_lo < simulation[0] - EPS or eval_hi > simulation[1] + EPS):
        raise MetricError(
            "evaluation_band_outside_simulation",
            f"评价带 [{eval_lo}, {eval_hi}] 超出仿真范围 {simulation}",
        )

    per_freq = _state_phase_metrics(
        states, declared, reference, targets, (eval_lo, eval_hi)
    )
    subtype = task.get("subtype", "digital")
    metrics: list[MetricResult] = []

    metrics.append(
        _metric_result(task, "phase_range_deg", lambda: min(per_freq["phase_range_deg"]))
    )
    metrics.append(
        _metric_result(task, "rms_phase_error_deg", lambda: max(per_freq["rms_phase_error_deg"]))
    )
    metrics.append(_metric_result(task, "mean_il_db", lambda: max(per_freq["mean_il_db"])))
    metrics.append(
        _metric_result(task, "il_variation_db", lambda: max(per_freq["il_variation_db"]))
    )
    metrics.append(
        _metric_result(task, "return_loss_db", lambda: min(per_freq["return_loss_db"]))
    )
    if "amplitude_imbalance_db" in task.get("limits", {}):
        metrics.append(
            _metric_result(
                task,
                "amplitude_imbalance_db",
                lambda: max(per_freq["il_variation_db"]),
                {"note": "状态间 S21 幅度极差；record 指标"},
            )
        )

    if "fbw_pct" in task.get("limits", {}):
        criterion = task.get("fbw_criterion", {})
        threshold = float(criterion.get("threshold_db", 10.0))
        center = plan.get("center_GHz", 0.5 * (eval_lo + eval_hi))
        ref_points = states[reference].points
        freq_to_index = {p.freq_ghz: i for i, p in enumerate(ref_points)}

        def fbw_value() -> float:
            # 带宽判据在完整仿真扫描上提取，以便评价带两侧保留余量；
            # 相移/RMS/IL/RL 仍然只在 evaluation_band_GHz 内判定。
            def worst_rl(p: SPoint) -> float:
                idx = freq_to_index[p.freq_ghz]
                return min(
                    -db20(states[name].points[idx].s[port][port])
                    for name in declared
                    for port in (0, 1)
                )

            fbw = extract_criterion_bandwidth(
                ref_points,
                worst_rl,
                threshold,
                center,
                higher_is_better=True,
            )
            return _check_fbw_edge(fbw, task, "fbw_pct")

        metrics.append(_metric_result(task, "fbw_pct", fbw_value))

    if subtype == "digital":
        if "phase_bits_min" in task.get("limits", {}):
            bits = targets_meta.get("phase_bits")
            metrics.append(
                _metric_result(
                    task,
                    "phase_bits_min",
                    lambda: (_ for _ in ()).throw(
                        MetricError("missing_phase_bits", "数字型任务卡未声明 phase_bits")
                    )
                    if bits is None
                    else float(bits),
                )
            )
        if "phase_states_min" in task.get("limits", {}):
            metrics.append(
                _metric_result(task, "phase_states_min", lambda: float(len(declared)))
            )
    elif subtype == "analog":
        if "phase_control_continuity" in task.get("limits", {}):
            control_step_max = float(targets_meta.get("control_step_max_deg", 10.0))
            max_hole = float(
                targets_meta.get("max_phase_gap_deg", control_step_max)
            )
            coverage_min = float(targets_meta.get("coverage_min_pct", 100.0))

            def continuity() -> bool:
                ordered = sorted(targets, key=lambda name: targets[name])
                target_gaps = [
                    targets[b] - targets[a]
                    for a, b in zip(ordered, ordered[1:])
                ]
                target_span = targets[ordered[-1]] - targets[ordered[0]]
                # 声明的控制态本身必须足够密；否则无法证明连续覆盖，
                # 这是“证据不足”的 INVALID，不是被测设计的性能 FAIL。
                if (
                    target_span <= EPS
                    or not target_gaps
                    or max(target_gaps) > control_step_max + EPS
                ):
                    raise MetricError(
                        "insufficient_control_sampling",
                        f"控制态目标间隔 {target_gaps} 超过 control_step_max_deg="
                        f"{control_step_max}；无法证明模拟连续覆盖",
                    )

                for measured in per_freq["unwrapped_by_frequency"]:
                    measured_sorted = sorted(measured)
                    measured_span = measured_sorted[-1] - measured_sorted[0]
                    if measured_span < target_span - 1e-6:
                        return False
                    holes = [
                        b - a for a, b in zip(measured_sorted, measured_sorted[1:])
                    ]
                    if any(hole > max_hole + EPS for hole in holes):
                        return False
                    covered = sum(hole for hole in holes if hole <= max_hole + EPS)
                    coverage = min(100.0, 100.0 * covered / target_span)
                    if coverage < coverage_min - EPS:
                        return False
                return True

            metrics.append(
                _metric_result(
                    task,
                    "phase_control_continuity",
                    continuity,
                    {
                        "control_step_max_deg": control_step_max,
                        "max_phase_gap_deg": max_hole,
                        "coverage_min_pct": coverage_min,
                        "coverage_rule": "同一频率下按实测相位排序，"
                        "覆盖长度=所有 <= max_phase_gap_deg 的相邻间隔之和；"
                        "coverage=覆盖长度/target_span",
                    },
                )
            )

    return _build_task_result(task, metrics)


# ---------------------------------------------------------------------------
# 功分器
# ---------------------------------------------------------------------------
@_invalid_on_metric_error
def evaluate_power_divider(task: dict, ds: Dataset) -> TaskResult:
    validate_dataset(ds, expected_ports=int(task.get("ports", 3)))

    plan = task["frequency_plan"]
    band = plan["band_GHz"]
    center = plan.get("center_GHz", 0.5 * (band[0] + band[1]))
    roles = task["port_roles"]
    input_port = _one_based(roles["input_port"])
    outputs = [_one_based(p) for p in roles["output_ports"]]
    eta = [float(x) for x in task["target_metrics"]["target_power_share"]]
    if len(outputs) < 2 or len(set(outputs)) != len(outputs) or input_port in outputs:
        raise MetricError("invalid_port_roles", "需要至少两个不重复输出端口，且不得包含输入")
    if any(p < 0 or p >= ds.ports for p in [input_port, *outputs]):
        raise MetricError("invalid_port_roles", "端口角色超出数据端口范围")
    if any(not math.isfinite(v) or v <= 0 for v in eta):
        raise MetricError("invalid_power_share", "目标功率份额必须为有限正数")
    pairs = [(i, j) for i in range(len(outputs)) for j in range(i+1, len(outputs))]
    if len(outputs) != len(eta):
        raise MetricError("power_share_mismatch", "输出端口数与目标功率份额数量不一致")
    if abs(sum(eta) - 1.0) > 1e-6:
        raise MetricError("power_share_not_normalized", f"目标功率份额之和为 {sum(eta)}")

    s = lambda r, c: (lambda p: db20(p.s[r][c]))
    band_vals = lambda fn, min_points=MIN_BAND_POINTS, name="band": _band_values(
        ds.points, band[0], band[1], fn, min_points, name
    )
    metrics: list[MetricResult] = []

    def excess_il() -> float:
        values = []
        for out, share in zip(outputs, eta):
            for _, mag_db in band_vals(s(out, input_port)):
                power = 10.0 ** (mag_db / 10.0)
                if power <= 0.0:
                    values.append(300.0)
                else:
                    values.append(10.0 * math.log10(share / power))
        return max(values)

    metrics.append(
        _metric_result(
            task,
            "excess_il_db",
            excess_il,
            {"formula": "10*log10(eta_k / |S_k1|^2)"},
        )
    )

    metrics.append(
        _metric_result(
            task,
            "return_loss_db",
            lambda: min(
                v
                for port in range(ds.ports)
                for _, v in band_vals(lambda p, port=port: -db20(p.s[port][port]))
            ),
        )
    )

    metrics.append(
        _metric_result(
            task,
            "isolation_db",
            lambda: min(
                v
                for i, j in pairs
                for a, b in [(outputs[i], outputs[j]), (outputs[j], outputs[i])]
                for _, v in band_vals(lambda p, a=a, b=b: -db20(p.s[a][b]))
            ),
        )
    )

    def split_ratio_error() -> float:
        values = []
        for i, j in pairs:
            target_ratio_db = 10.0 * math.log10(eta[i] / eta[j])
            for (_, a), (_, b) in zip(band_vals(s(outputs[i], input_port)), band_vals(s(outputs[j], input_port))):
                values.append(abs((a - b) - target_ratio_db))
        return max(values)

    metrics.append(
        _metric_result(
            task,
            "split_ratio_error_db",
            split_ratio_error,
            {"formula": "|20*log10(|S_out1|/|S_out2|) - 10*log10(eta_out1/eta_out2)|"},
        )
    )

    if "phase_imbalance_deg" in task.get("limits", {}):
        def phase_imbalance() -> float:
            selected = _points_in_band(
                ds.points, band[0], band[1], MIN_BAND_POINTS, "band"
            )
            return max(
                abs(
                    wrap_180(
                        phase_deg(p.s[outputs[i]][input_port])
                        - phase_deg(p.s[outputs[j]][input_port])
                    )
                )
                for p in selected
                for i, j in pairs
            )

        metrics.append(_metric_result(task, "phase_imbalance_deg", phase_imbalance))

    if "fbw_pct" in task.get("limits", {}):
        criterion = task.get("fbw_criterion", {})
        threshold = float(criterion.get("threshold_db", 10.0))

        def fbw_value() -> float:
            fbw = extract_criterion_bandwidth(
                ds.points,
                lambda p: min(-db20(p.s[i][i]) for i in range(ds.ports)),
                threshold,
                center,
                higher_is_better=True,
            )
            return _check_fbw_edge(fbw, task, "fbw_pct")

        metrics.append(_metric_result(task, "fbw_pct", fbw_value))

    return _build_task_result(task, metrics)


# ---------------------------------------------------------------------------
# 任务入口与套件聚合
# ---------------------------------------------------------------------------
def evaluate_task(task: dict, data) -> TaskResult:
    """按器件类型分派；任何无法可信计算的异常都收敛成 INVALID。"""
    device = task.get("device")
    try:
        if device == "filter":
            return evaluate_filter(task, data)
        if device == "coupler":
            return evaluate_coupler(task, data)
        if device == "phase_shifter":
            if not isinstance(data, dict):
                raise MetricError("missing_state_data", "移相器需要 state->Dataset 的字典")
            return evaluate_phase_shifter(task, data)
        if device == "power_divider":
            return evaluate_power_divider(task, data)
        raise MetricError("unknown_device", f"未知器件类型: {device}")
    except MetricError as exc:
        return _invalid_task_result(task, exc)
    except Exception as exc:  # 防御性：参考实现不允许静默把异常当 FAIL
        return _invalid_task_result(
            task,
            MetricError("evaluation_exception", f"{type(exc).__name__}: {exc}"),
        )


def evaluate_task_trials(task: dict, trials: Sequence[object]) -> TaskResult:
    """同一 task_id 的重复试验：全部有效后逐指标取 worst，再重新判 hard。

    不同 task_id 不得调用本函数合并；套件统计请用 ``evaluate_suite``。
    """
    results = [evaluate_task(task, trial) for trial in trials]
    if not results:
        return _invalid_task_result(task, MetricError("no_trials", "没有重复试验数据"))
    if any(r.status is Status.INVALID for r in results):
        invalid = [r for r in results if r.status is Status.INVALID]
        return TaskResult(
            task_id=task.get("task_id", "unknown"),
            device=task.get("device", "unknown"),
            status=Status.INVALID,
            metrics=[],
            invalid_reasons=[f"trial {r.task_id}: {', '.join(r.invalid_reasons)}" for r in invalid],
            trial_results=results,
        )

    by_name: dict[str, list[MetricResult]] = {}
    for result in results:
        for metric in result.metrics:
            by_name.setdefault(metric.metric, []).append(metric)

    merged: list[MetricResult] = []
    for name, items in by_name.items():
        limit = items[0].limit
        role = items[0].role
        direction = items[0].direction
        if direction == "exact" and isinstance(limit, bool):
            value = all(bool(item.value) for item in items)
        elif direction == "lower_is_better":
            value = max(float(item.value) for item in items)
        elif direction == "higher_is_better":
            value = min(float(item.value) for item in items)
        else:
            value = items[0].value
        ok = judge(value, limit, direction) if limit is not None else False
        merged.append(
            MetricResult(
                metric=name,
                value=value,
                limit=limit,
                direction=direction,
                role=role,
                status=Status.PASS if ok else Status.FAIL,
                reason="worst_of_trials_within_limit" if ok else "worst_of_trials_violated",
                details={"trial_count": len(items)},
            )
        )

    if not merged:
        return _invalid_task_result(
            task, MetricError("no_metrics_in_trials", "重复试验没有产生任何指标")
        )

    result = _build_task_result(task, merged)
    result.trial_results = results
    return result


def evaluate_suite(results: Sequence[TaskResult]) -> dict:
    """套件统计：各任务独立判定，只数 Pass/Fail/Invalid，不跨任务取 worst。"""
    total = len(results)
    passed = sum(1 for r in results if r.status is Status.PASS)
    failed = sum(1 for r in results if r.status is Status.FAIL)
    invalid = sum(1 for r in results if r.status is Status.INVALID)
    valid = passed + failed
    return {
        "total_tasks": total,
        "pass_count": passed,
        "fail_count": failed,
        "invalid_count": invalid,
        "success_rate": (passed / total) if total else None,
        "success_rate_valid": (passed / valid) if valid else None,
        "invalid_rate": (invalid / total) if total else None,
        "note": "任务独立判 Pass/Fail；worst 只用于同一 task_id 的重复试验。",
    }
