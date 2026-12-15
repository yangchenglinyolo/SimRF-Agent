"""合成 S 参数数值测试。

这些测试不依赖 HFSS，只验证“指标提取口径”本身：
- 阈值边界（闭区间）；
- 端口顺序与端口交换；
- 3 dB 交叉点线性插值；
- ±180° 相位折叠/解缠；
- 频率采样不足；
- 缺失状态/端口；
- INVALID 与 FAIL 分离；
- 任务独立判定与同任务 worst 的边界。
"""

from __future__ import annotations

import cmath
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from emdesignarena.metrics import (  # noqa: E402
    Dataset,
    MetricError,
    SPoint,
    Status,
    evaluate_coupler,
    evaluate_filter,
    evaluate_phase_shifter,
    evaluate_power_divider,
    evaluate_suite,
    evaluate_task_trials,
    extract_3db_bandwidth,
    extract_criterion_bandwidth,
    judge,
    wrap_180,
)
from emdesignarena.touchstone import read_touchstone  # noqa: E402


TASKS_DIR = ROOT / "benchmarks" / "tasks"


def load_task(name: str) -> dict:
    return json.loads((TASKS_DIR / name).read_text(encoding="utf-8"))


def _linear_from_db(db: float) -> float:
    return 10.0 ** (db / 20.0)


def _s2(freq: float, s11_db: float, s21_db: float, phase_deg: float = 0.0) -> SPoint:
    s11 = _linear_from_db(s11_db)
    s21 = _linear_from_db(s21_db) * cmath.exp(1j * math.radians(phase_deg))
    return SPoint(freq_ghz=freq, s=((s11, s21), (s21, s11)))


def make_filter_dataset(
    passband_il_db: float = 0.5,
    passband_rl_db: float = 15.0,
    stopband_att_db: float = 20.0,
    f_start: float = 2.0,
    f_stop: float = 6.0,
    step: float = 0.01,
    sparse_passband: bool = False,
    flat_response: bool = False,
    narrow_3db: bool = False,
) -> Dataset:
    """构造带通响应：通带 3.325-3.675 GHz，3 dB 带略宽于通带。"""
    points = []
    if sparse_passband:
        freqs = [2.0, 3.325, 3.5, 3.675, 6.0]
    else:
        count = int(round((f_stop - f_start) / step))
        freqs = [f_start + i * step for i in range(count + 1)]
        # 把任务卡冻结的通带边缘显式放进网格，避免“边缘刚好落在两个采样点之间”
        # 时把过渡带的滚降插值成通带 IL/RL，从而伪造出边界失败。
        freqs = sorted(set(freqs + [3.325, 3.675]))

    for f in freqs:
        if flat_response:
            il_db = -1.0
            rl_db = -15.0
        elif narrow_3db:
            # 通带名义上很宽，但实际 3 dB 带只有 3.45-3.55 GHz。
            if 3.45 <= f <= 3.55:
                il_db = -0.2
            elif 3.35 <= f < 3.45:
                il_db = -8.0
            elif 3.55 < f <= 3.65:
                il_db = -8.0
            else:
                il_db = -20.0
            rl_db = -15.0
        elif 3.325 <= f <= 3.675:
            # 中心略高、边缘略低，模拟真实滤波器的缓变峰值；
            # 否则完全平坦的通带会让“峰值频点”由浮点噪声决定。
            x = (f - 3.5) / 0.175
            il_db = -passband_il_db + 0.05 * (1.0 - x * x)
            rl_db = -passband_rl_db
        elif 3.15 <= f < 3.325:
            t = (f - 3.15) / 0.175
            il_db = -20.0 + t * (20.0 - passband_il_db)
            rl_db = -1.0 + t * (-passband_rl_db + 1.0)
        elif 3.675 < f <= 3.85:
            t = (f - 3.675) / 0.175
            il_db = -passband_il_db + t * (-20.0 + passband_il_db)
            rl_db = -passband_rl_db + t * (-1.0 + passband_rl_db)
        else:
            il_db = -stopband_att_db
            rl_db = -1.0
        # 1 ns 线性相位，群时延应为常数。
        phase_db = -360.0 * f
        points.append(_s2(f, rl_db, il_db, phase_db))
    return Dataset(points=points, ports=2)


def _rl_profile(f: float, rl_in_band: float = 20.0) -> float:
    """带内 RL 高、带外 RL 低，用于测试 FBW 判据的交叉点。"""
    if 3.325 <= f <= 3.675:
        return rl_in_band
    if 3.225 < f < 3.325:
        t = (f - 3.225) / 0.1
        return 5.0 + t * (rl_in_band - 5.0)
    if 3.675 < f < 3.775:
        t = (f - 3.675) / 0.1
        return rl_in_band - t * (rl_in_band - 5.0)
    return 5.0


def make_coupler_dataset(
    amp_imbalance_db: float = 0.0,
    phase_error_deg: float = 0.0,
    isolation_db: float = 25.0,
    rl_in_band: float = 20.0,
    phase21_deg: float = 0.0,
    phase31_deg: float = -90.0,
    f_start: float = 2.5,
    f_stop: float = 4.5,
    step: float = 0.01,
) -> Dataset:
    points = []
    count = int(round((f_stop - f_start) / step))
    for i in range(count + 1):
        f = f_start + i * step
        rl = _rl_profile(f, rl_in_band)
        diag = _linear_from_db(-rl)
        s21 = _linear_from_db(-3.0103) * cmath.exp(1j * math.radians(phase21_deg))
        s31 = _linear_from_db(-3.0103 - amp_imbalance_db) * cmath.exp(
            1j * math.radians(phase31_deg + phase_error_deg)
        )
        s41 = _linear_from_db(-isolation_db)
        s23 = _linear_from_db(-isolation_db)
        s = [[0j for _ in range(4)] for _ in range(4)]
        for p in range(4):
            s[p][p] = diag
        s[1][0] = s[0][1] = s21
        s[2][0] = s[0][2] = s31
        s[3][0] = s[0][3] = s41
        s[2][1] = s[1][2] = s23
        points.append(SPoint(freq_ghz=f, s=tuple(tuple(row) for row in s)))
    return Dataset(points=points, ports=4)


def make_phase_states(
    targets: dict[str, float],
    il_db: dict[str, float] | None = None,
    errors_deg: dict[str, float] | None = None,
    rl_db: float = 15.0,
    f_start: float = 2.5,
    f_stop: float = 4.5,
    step: float = 0.01,
    solver_valid: bool = True,
) -> dict[str, Dataset]:
    il_db = il_db or {}
    errors_deg = errors_deg or {}
    states = {}
    for name, target in targets.items():
        points = []
        count = int(round((f_stop - f_start) / step))
        for i in range(count + 1):
            f = f_start + i * step
            il = il_db.get(name, 1.0)
            err = errors_deg.get(name, 0.0)
            s21 = _linear_from_db(-il) * cmath.exp(1j * math.radians(target + err))
            s11 = _linear_from_db(-rl_db)
            points.append(SPoint(freq_ghz=f, s=((s11, s21), (s21, s11))))
        states[name] = Dataset(
            points=points,
            ports=2,
            state=name,
            solver_valid=solver_valid,
        )
    return states


def make_divider_dataset(
    excess_il_db: float = 0.39,
    rl_in_band: float = 20.0,
    isolation_db: float = 25.0,
    amp_imbalance_db: float = 0.0,
    phase_imbalance_deg: float = 0.0,
    eta: tuple[float, float] = (0.5, 0.5),
    f_start: float = 2.5,
    f_stop: float = 4.5,
    step: float = 0.01,
) -> Dataset:
    points = []
    count = int(round((f_stop - f_start) / step))
    for i in range(count + 1):
        f = f_start + i * step
        rl = _rl_profile(f, rl_in_band)
        diag = _linear_from_db(-rl)
        s21_db = 10.0 * math.log10(eta[0]) - excess_il_db
        s31_db = 10.0 * math.log10(eta[1]) - excess_il_db - amp_imbalance_db
        s21 = _linear_from_db(s21_db)
        s31 = _linear_from_db(s31_db) * cmath.exp(
            1j * math.radians(phase_imbalance_deg)
        )
        s23 = _linear_from_db(-isolation_db)
        s = [
            [diag, s21, s31],
            [s21, diag, s23],
            [s31, s23, diag],
        ]
        points.append(SPoint(freq_ghz=f, s=tuple(tuple(row) for row in s)))
    return Dataset(points=points, ports=3)


def _metric(result, name: str):
    for metric in result.metrics:
        if metric.metric == name:
            return metric
    raise AssertionError(f"没有指标 {name}: {[m.metric for m in result.metrics]}")


class TestJudgeAndWrap(unittest.TestCase):
    def test_boundary_inclusive_lower(self):
        self.assertTrue(judge(2.0, 2.0, "lower_is_better"))
        self.assertFalse(judge(2.0000001, 2.0, "lower_is_better"))

    def test_boundary_inclusive_higher(self):
        self.assertTrue(judge(10.0, 10.0, "higher_is_better"))
        self.assertFalse(judge(9.999999, 10.0, "higher_is_better"))

    def test_wrap_180(self):
        self.assertAlmostEqual(wrap_180(190.0), -170.0)
        self.assertAlmostEqual(wrap_180(-190.0), 170.0)
        self.assertAlmostEqual(wrap_180(360.0), 0.0)
        self.assertAlmostEqual(wrap_180(-360.0), 0.0)


class TestFilterMetrics(unittest.TestCase):
    def setUp(self):
        self.task = load_task("filter_3p5_3rd_order_bpf.json")

    def test_expected_pass(self):
        result = evaluate_filter(self.task, make_filter_dataset())
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertAlmostEqual(_metric(result, "passband_il_max_db").value, 0.5)
        self.assertAlmostEqual(_metric(result, "passband_rl_min_db").value, 15.0)
        self.assertAlmostEqual(_metric(result, "stopband_attenuation_min_db").value, 20.0)
        self.assertLess(_metric(result, "group_delay_variation_ns").value, 1e-6)

    def test_expected_fail_il(self):
        result = evaluate_filter(self.task, make_filter_dataset(passband_il_db=2.5))
        self.assertEqual(result.status, Status.FAIL)
        self.assertIn("passband_il_max_db", result.hard_failures)

    def test_boundary_il_exactly_at_limit_passes(self):
        result = evaluate_filter(self.task, make_filter_dataset(passband_il_db=2.0))
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertEqual(_metric(result, "passband_il_max_db").status, Status.PASS)

    def test_boundary_rl_exactly_at_limit_passes(self):
        result = evaluate_filter(self.task, make_filter_dataset(passband_rl_db=10.0))
        self.assertEqual(result.status, Status.PASS, result.to_dict())

    def test_boundary_stopband_exactly_at_limit_passes(self):
        result = evaluate_filter(self.task, make_filter_dataset(stopband_att_db=15.0))
        self.assertEqual(result.status, Status.PASS, result.to_dict())

    def test_3db_interpolation_is_not_nearest_sample(self):
        # -20, -5, 0, -5, -20 dB；-3 dB 交叉点应在 3.35 / 3.65 GHz。
        points = [
            _s2(3.0, -1.0, -20.0),
            _s2(3.25, -1.0, -5.0),
            _s2(3.5, -1.0, 0.0),
            _s2(3.75, -1.0, -5.0),
            _s2(4.0, -1.0, -20.0),
        ]
        bw = extract_3db_bandwidth(points)
        self.assertAlmostEqual(bw["f_low_GHz"], 3.35, places=6)
        self.assertAlmostEqual(bw["f_high_GHz"], 3.65, places=6)
        # FBW = (fH-fL)/f0 = 2(fH-fL)/(fH+fL) = 0.3/3.5 = 8.5714%。
        self.assertAlmostEqual(bw["fbw_pct"], 0.3 / 3.5 * 100, places=6)

    def test_no_3db_crossing_is_invalid_not_fail(self):
        result = evaluate_filter(self.task, make_filter_dataset(flat_response=True))
        self.assertEqual(result.status, Status.INVALID)
        self.assertEqual(_metric(result, "bw_3db_pct").reason, "no_3db_crossing")
        self.assertEqual(result.hard_failures, [])

    def test_sparse_passband_is_invalid(self):
        result = evaluate_filter(self.task, make_filter_dataset(sparse_passband=True))
        self.assertEqual(result.status, Status.INVALID)
        reasons = " ".join(result.invalid_reasons)
        self.assertIn("insufficient_frequency_sampling", reasons)

    def test_passband_outside_3db_is_invalid(self):
        result = evaluate_filter(self.task, make_filter_dataset(narrow_3db=True))
        self.assertEqual(result.status, Status.INVALID)
        reasons = " ".join(result.invalid_reasons)
        self.assertIn("passband_not_subset_of_3db_band", reasons)

    def test_nan_is_invalid(self):
        ds = make_filter_dataset()
        bad = list(ds.points)
        bad[10] = SPoint(freq_ghz=bad[10].freq_ghz, s=((complex(math.nan, 0), 0j), (0j, 0j)))
        result = evaluate_filter(self.task, Dataset(points=bad, ports=2))
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("non_finite_s_parameter", " ".join(result.invalid_reasons))

    def test_solver_failure_is_invalid_not_fail(self):
        ds = make_filter_dataset()
        ds.solver_valid = False
        ds.solver_message = "max delta S not converged"
        result = evaluate_filter(self.task, ds)
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("solver_not_converged", " ".join(result.invalid_reasons))


class TestCouplerMetrics(unittest.TestCase):
    def setUp(self):
        self.task = load_task("coupler_3p5_branchline.json")

    def test_expected_pass(self):
        result = evaluate_coupler(self.task, make_coupler_dataset())
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertLess(_metric(result, "coupling_error_db").value, 1e-6)
        self.assertGreaterEqual(_metric(result, "return_loss_db").value, 10.0)
        self.assertAlmostEqual(_metric(result, "isolation_db").value, 25.0)
        self.assertGreaterEqual(_metric(result, "fbw_pct").value, 10.0)

    def test_amplitude_fail(self):
        result = evaluate_coupler(self.task, make_coupler_dataset(amp_imbalance_db=1.5))
        self.assertEqual(result.status, Status.FAIL)
        self.assertIn("amplitude_imbalance_db", result.hard_failures)

    def test_phase_fail(self):
        result = evaluate_coupler(self.task, make_coupler_dataset(phase_error_deg=11.0))
        self.assertEqual(result.status, Status.FAIL)
        self.assertIn("phase_imbalance_deg", result.hard_failures)

    def test_isolation_fail(self):
        result = evaluate_coupler(self.task, make_coupler_dataset(isolation_db=12.0))
        self.assertEqual(result.status, Status.FAIL)
        self.assertIn("isolation_db", result.hard_failures)

    def test_boundary_coupling_error_exactly_at_limit(self):
        result = evaluate_coupler(self.task, make_coupler_dataset(amp_imbalance_db=1.0))
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertAlmostEqual(_metric(result, "coupling_error_db").value, 1.0)

    def test_phase_wrap_near_180(self):
        # S21=179°, S31=89°，差值为 90°；不能因为接近 ±180° 就插值成 0°。
        result = evaluate_coupler(
            self.task,
            make_coupler_dataset(phase21_deg=179.0, phase31_deg=89.0),
        )
        self.assertAlmostEqual(_metric(result, "phase_imbalance_deg").value, 0.0, places=6)
        self.assertEqual(result.status, Status.PASS, result.to_dict())

    def test_fbw_criterion_interpolation(self):
        ds = make_coupler_dataset()
        bw = extract_criterion_bandwidth(
            ds.points,
            lambda p: min(-20.0 * math.log10(abs(p.s[i][i])) for i in range(4)),
            10.0,
            3.5,
            higher_is_better=True,
        )
        self.assertLess(bw["f_low_GHz"], 3.325)
        self.assertGreater(bw["f_high_GHz"], 3.675)
        self.assertFalse(bw["edge_limited"])

    def test_fbw_edge_not_resolved_is_invalid(self):
        # 仿真范围太窄且判据一直成立，不能证明达到 10%。
        ds = make_coupler_dataset(f_start=3.4, f_stop=3.6, step=0.005, rl_in_band=20.0)
        result = evaluate_coupler(self.task, ds)
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("bandwidth_edge_not_resolved", " ".join(result.invalid_reasons))

    def test_missing_port_is_invalid(self):
        ds = make_coupler_dataset()
        bad = [SPoint(p.freq_ghz, tuple(tuple(row[:3]) for row in p.s[:3])) for p in ds.points]
        result = evaluate_coupler(self.task, Dataset(points=bad, ports=3))
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("port_count_mismatch", " ".join(result.invalid_reasons))


class TestPhaseShifterMetrics(unittest.TestCase):
    def setUp(self):
        self.task = load_task("phase_shifter_3p5_reflective.json")
        self.targets = {"state_0": 0.0, "state_1": 45.0, "state_2": 90.0}

    def test_expected_pass(self):
        result = evaluate_phase_shifter(self.task, make_phase_states(self.targets))
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertAlmostEqual(_metric(result, "phase_range_deg").value, 90.0)
        self.assertAlmostEqual(_metric(result, "rms_phase_error_deg").value, 0.0)
        self.assertAlmostEqual(_metric(result, "mean_il_db").value, 1.0)
        self.assertAlmostEqual(_metric(result, "il_variation_db").value, 0.0)
        self.assertGreaterEqual(_metric(result, "fbw_pct").value, 20.0)

    def test_rms_fail(self):
        # 相位误差是相对参考态的“差分相位误差”：参考态固定为 0 误差，
        # 另外两个状态各偏 15°，RMS = sqrt(2*15^2/3) ≈ 12.25°。
        errors = {"state_0": 0.0, "state_1": 15.0, "state_2": 15.0}
        result = evaluate_phase_shifter(
            self.task, make_phase_states(self.targets, errors_deg=errors)
        )
        self.assertEqual(result.status, Status.FAIL)
        self.assertIn("rms_phase_error_deg", result.hard_failures)

    def test_rms_boundary_exactly_at_limit(self):
        # 三个状态全部参与 RMS，其中参考态误差为 0；
        # 要让 RMS 恰好 10°，另外两态各偏 sqrt(150)°。
        edge_error = math.sqrt(150.0)
        errors = {"state_0": 0.0, "state_1": edge_error, "state_2": edge_error}
        result = evaluate_phase_shifter(
            self.task, make_phase_states(self.targets, errors_deg=errors)
        )
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertAlmostEqual(_metric(result, "rms_phase_error_deg").value, 10.0)

    def test_missing_state_is_invalid(self):
        states = make_phase_states(self.targets)
        del states["state_1"]
        result = evaluate_phase_shifter(self.task, states)
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("missing_state", " ".join(result.invalid_reasons))

    def test_phase_wrap_range(self):
        # 0/170/190°：0→170→-170（即 190°），解缠后范围应为 190°。
        targets = {"s0": 0.0, "s1": 170.0, "s2": 190.0}
        states = make_phase_states(targets)
        task = dict(self.task)
        task["reference_state"] = "s0"
        task["target_metrics"] = {
            **self.task["target_metrics"],
            "states": list(targets),
            "phase_target_deg": targets,
        }
        result = evaluate_phase_shifter(task, states)
        self.assertAlmostEqual(_metric(result, "phase_range_deg").value, 190.0, places=6)
        self.assertAlmostEqual(_metric(result, "rms_phase_error_deg").value, 0.0, places=6)

    def test_rms_wrap_350_and_minus_10(self):
        targets = {"s0": 0.0, "s1": 350.0}
        states = make_phase_states(targets, errors_deg={"s0": 0.0, "s1": -360.0})
        task = dict(self.task)
        task["reference_state"] = "s0"
        task["target_metrics"] = {
            **self.task["target_metrics"],
            "states": list(targets),
            "phase_target_deg": targets,
        }
        result = evaluate_phase_shifter(task, states)
        self.assertAlmostEqual(_metric(result, "rms_phase_error_deg").value, 0.0, places=6)

    def test_two_states_pass_easy_floor(self):
        targets = {"s0": 0.0, "s1": 90.0}
        task = dict(self.task)
        task["reference_state"] = "s0"
        task["target_metrics"] = {
            **self.task["target_metrics"],
            "states": list(targets),
            "phase_target_deg": targets,
        }
        result = evaluate_phase_shifter(task, make_phase_states(targets))
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertAlmostEqual(_metric(result, "phase_states_min").value, 2.0)

    def test_one_state_fails_states_min(self):
        targets = {"s0": 0.0}
        task = dict(self.task)
        task["reference_state"] = "s0"
        task["target_metrics"] = {
            **self.task["target_metrics"],
            "states": list(targets),
            "phase_target_deg": targets,
        }
        result = evaluate_phase_shifter(task, make_phase_states(targets))
        self.assertEqual(result.status, Status.FAIL)
        self.assertIn("phase_states_min", result.hard_failures)

    def test_undeclared_reference_state_is_invalid(self):
        # 冻结的参考态指向未声明状态时必须 INVALID，不能静默改选最低相位态。
        task = dict(self.task)
        task["reference_state"] = "state_9"
        result = evaluate_phase_shifter(task, make_phase_states(self.targets))
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("reference_state_not_declared", " ".join(result.invalid_reasons))

    def test_missing_reference_state_field_is_invalid(self):
        task = dict(self.task)
        task.pop("reference_state")
        result = evaluate_phase_shifter(task, make_phase_states(self.targets))
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("missing_reference_state", " ".join(result.invalid_reasons))

    def test_missing_reference_dataset_is_invalid(self):
        states = make_phase_states(self.targets)
        del states["state_0"]
        result = evaluate_phase_shifter(self.task, states)
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("missing_reference_state", " ".join(result.invalid_reasons))

    def test_evaluation_band_excludes_sweep_margin(self):
        # 评价带 3.15-3.85 GHz 之外故意加入坏相位/坏匹配/高插损；
        # 相位/RMS/IL/RL 必须只统计评价带内，不能把扫描余量算进去。
        states = make_phase_states(self.targets)
        for name, dataset in states.items():
            points = []
            for point in dataset.points:
                f = point.freq_ghz
                if 3.15 - 1e-9 <= f <= 3.85 + 1e-9:
                    points.append(point)
                    continue
                phase = cmath.phase(point.s[1][0]) + math.radians(60.0)
                s21 = _linear_from_db(-12.0) * cmath.exp(1j * phase)
                s11 = _linear_from_db(-4.0)
                points.append(SPoint(freq_ghz=f, s=((s11, s21), (s21, s11))))
            dataset.points = points
        result = evaluate_phase_shifter(self.task, states)
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertAlmostEqual(_metric(result, "rms_phase_error_deg").value, 0.0)
        self.assertAlmostEqual(_metric(result, "mean_il_db").value, 1.0)
        self.assertGreaterEqual(_metric(result, "fbw_pct").value, 20.0)

    def test_missing_evaluation_band_is_invalid(self):
        task = dict(self.task)
        task["frequency_plan"] = {
            k: v for k, v in self.task["frequency_plan"].items()
            if k != "evaluation_band_GHz"
        }
        result = evaluate_phase_shifter(task, make_phase_states(self.targets))
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("missing_evaluation_band", " ".join(result.invalid_reasons))

    def test_il_variation_fail(self):
        il = {"state_0": 1.0, "state_1": 3.5, "state_2": 1.0}
        result = evaluate_phase_shifter(
            self.task, make_phase_states(self.targets, il_db=il)
        )
        self.assertEqual(result.status, Status.FAIL)
        self.assertIn("il_variation_db", result.hard_failures)

    def test_analog_measured_phase_hole_fails(self):
        # 控制态采样足够密（5°），但中间状态的实测相位跑到 +100°，
        # 在测量结果里留下两段 >10° 的空洞 -> 连续性 Hard FAIL。
        targets = {f"s{i}": float(i * 5) for i in range(19)}
        errors = {f"s{i}": 100.0 for i in range(5, 14)}
        task = dict(self.task)
        task["subtype"] = "analog"
        task["reference_state"] = "s0"
        task["target_metrics"] = {
            "states": list(targets),
            "phase_target_deg": targets,
            "control_step_max_deg": 10.0,
            "max_phase_gap_deg": 10.0,
            "coverage_min_pct": 100.0,
        }
        task["limits"] = {
            "phase_range_deg": 90.0,
            "phase_control_continuity": True,
            "rms_phase_error_deg": 10.0,
            "mean_il_db": 3.0,
            "il_variation_db": 1.5,
            "return_loss_db": 10.0,
            "fbw_pct": 20.0,
        }
        task["roles"] = {name: "hard" for name in task["limits"]}
        result = evaluate_phase_shifter(
            task, make_phase_states(targets, errors_deg=errors)
        )
        self.assertEqual(result.status, Status.FAIL)
        self.assertIn("phase_control_continuity", result.hard_failures)

    def test_analog_coarse_control_sampling_is_invalid(self):
        # 模拟型只声明 0/45/90° 三个控制态，无法证明连续覆盖；
        # 这是证据不足的 INVALID，不冒充性能 FAIL。
        targets = {"s0": 0.0, "s1": 45.0, "s2": 90.0}
        task = dict(self.task)
        task["subtype"] = "analog"
        task["reference_state"] = "s0"
        task["target_metrics"] = {
            "states": list(targets),
            "phase_target_deg": targets,
            "control_step_max_deg": 10.0,
            "max_phase_gap_deg": 10.0,
            "coverage_min_pct": 100.0,
        }
        task["limits"] = {
            "phase_range_deg": 90.0,
            "phase_control_continuity": True,
            "rms_phase_error_deg": 10.0,
            "mean_il_db": 3.0,
            "il_variation_db": 1.5,
            "return_loss_db": 10.0,
            "fbw_pct": 20.0,
        }
        task["roles"] = {name: "hard" for name in task["limits"]}
        result = evaluate_phase_shifter(task, make_phase_states(targets))
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("insufficient_control_sampling", " ".join(result.invalid_reasons))

    def test_analog_continuity_dense_passes(self):
        targets = {f"s{i}": float(i * 5) for i in range(19)}
        task = dict(self.task)
        task["subtype"] = "analog"
        task["reference_state"] = "s0"
        task["target_metrics"] = {
            "states": list(targets),
            "phase_target_deg": targets,
            "control_step_max_deg": 10.0,
            "max_phase_gap_deg": 10.0,
            "coverage_min_pct": 100.0,
        }
        task["limits"] = {
            "phase_range_deg": 90.0,
            "phase_control_continuity": True,
            "rms_phase_error_deg": 10.0,
            "mean_il_db": 3.0,
            "il_variation_db": 1.5,
            "return_loss_db": 10.0,
            "fbw_pct": 20.0,
        }
        task["roles"] = {name: "hard" for name in task["limits"]}
        result = evaluate_phase_shifter(task, make_phase_states(targets))
        self.assertEqual(result.status, Status.PASS, result.to_dict())

    def test_state_frequency_grid_mismatch_is_invalid(self):
        states = make_phase_states(self.targets)
        states["state_1"].points = states["state_1"].points[:-1]
        result = evaluate_phase_shifter(self.task, states)
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("state_frequency_grid_mismatch", " ".join(result.invalid_reasons))


class TestDividerMetrics(unittest.TestCase):
    def setUp(self):
        self.task = load_task("divider_3p5_wilkinson.json")

    def test_expected_pass(self):
        result = evaluate_power_divider(self.task, make_divider_dataset())
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertAlmostEqual(_metric(result, "excess_il_db").value, 0.39, places=6)
        self.assertAlmostEqual(_metric(result, "isolation_db").value, 25.0)
        self.assertAlmostEqual(_metric(result, "split_ratio_error_db").value, 0.0)
        self.assertGreaterEqual(_metric(result, "fbw_pct").value, 10.0)

    def test_expected_fail_excess_il(self):
        result = evaluate_power_divider(self.task, make_divider_dataset(excess_il_db=1.5))
        self.assertEqual(result.status, Status.FAIL)
        self.assertIn("excess_il_db", result.hard_failures)

    def test_isolation_fail(self):
        result = evaluate_power_divider(self.task, make_divider_dataset(isolation_db=12.0))
        self.assertEqual(result.status, Status.FAIL)
        self.assertIn("isolation_db", result.hard_failures)

    def test_boundary_excess_il_exactly_at_limit(self):
        result = evaluate_power_divider(self.task, make_divider_dataset(excess_il_db=1.0))
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertAlmostEqual(_metric(result, "excess_il_db").value, 1.0, places=6)

    def test_soft_phase_imbalance_does_not_fail_task(self):
        result = evaluate_power_divider(
            self.task, make_divider_dataset(phase_imbalance_deg=8.0)
        )
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertIn("phase_imbalance_deg", result.soft_failures)

    def test_unequal_ratio_uses_target_not_absolute_amplitude(self):
        task = dict(self.task)
        task["subtype"] = "unequal"
        task["target_metrics"] = {"target_power_share": [2.0 / 3.0, 1.0 / 3.0]}
        task["limits"] = {
            "excess_il_db": 1.0,
            "return_loss_db": 10.0,
            "isolation_db": 15.0,
            "split_ratio_error_db": 0.7,
            "phase_imbalance_deg": 5.0,
            "fbw_pct": 10.0,
        }
        task["roles"] = {
            "excess_il_db": "hard",
            "return_loss_db": "hard",
            "isolation_db": "hard",
            "split_ratio_error_db": "hard",
            "phase_imbalance_deg": "soft",
            "fbw_pct": "hard",
        }
        # 两个输出同时多 1 dB 额外损耗，但相对目标功分比仍正确。
        result = evaluate_power_divider(
            task,
            make_divider_dataset(
                excess_il_db=1.0,
                eta=(2.0 / 3.0, 1.0 / 3.0),
            ),
        )
        self.assertEqual(result.status, Status.PASS, result.to_dict())
        self.assertAlmostEqual(_metric(result, "split_ratio_error_db").value, 0.0, places=6)

    def test_missing_port_is_invalid(self):
        ds = make_divider_dataset()
        bad = [SPoint(p.freq_ghz, tuple(tuple(row[:2]) for row in p.s[:2])) for p in ds.points]
        result = evaluate_power_divider(self.task, Dataset(points=bad, ports=2))
        self.assertEqual(result.status, Status.INVALID)
        self.assertIn("port_count_mismatch", " ".join(result.invalid_reasons))


class TestSuiteAndTrials(unittest.TestCase):
    def test_suite_success_rate_does_not_take_cross_task_worst(self):
        filter_task = load_task("filter_3p5_3rd_order_bpf.json")
        pass_result = evaluate_filter(filter_task, make_filter_dataset())
        fail_result = evaluate_filter(
            filter_task, make_filter_dataset(passband_il_db=2.5)
        )
        suite = evaluate_suite([pass_result, fail_result])
        self.assertEqual(suite["pass_count"], 1)
        self.assertEqual(suite["fail_count"], 1)
        self.assertAlmostEqual(suite["success_rate"], 0.5)
        self.assertAlmostEqual(suite["success_rate_valid"], 0.5)

    def test_suite_counts_invalid_separately(self):
        filter_task = load_task("filter_3p5_3rd_order_bpf.json")
        pass_result = evaluate_filter(filter_task, make_filter_dataset())
        invalid_result = evaluate_filter(filter_task, make_filter_dataset(flat_response=True))
        suite = evaluate_suite([pass_result, invalid_result])
        self.assertEqual(suite["invalid_count"], 1)
        self.assertAlmostEqual(suite["success_rate"], 0.5)
        self.assertAlmostEqual(suite["invalid_rate"], 0.5)

    def test_same_task_trials_use_worst(self):
        filter_task = load_task("filter_3p5_3rd_order_bpf.json")
        merged = evaluate_task_trials(
            filter_task,
            [
                make_filter_dataset(passband_il_db=0.5),
                make_filter_dataset(passband_il_db=2.5),
            ],
        )
        self.assertEqual(merged.status, Status.FAIL)
        self.assertAlmostEqual(_metric(merged, "passband_il_max_db").value, 2.5)

    def test_same_task_trials_any_invalid_makes_task_invalid(self):
        filter_task = load_task("filter_3p5_3rd_order_bpf.json")
        merged = evaluate_task_trials(
            filter_task,
            [
                make_filter_dataset(passband_il_db=0.5),
                make_filter_dataset(flat_response=True),
            ],
        )
        self.assertEqual(merged.status, Status.INVALID)


class TestTouchstone(unittest.TestCase):
    def test_ma_two_port_order(self):
        text = "\n".join(
            [
                "! synthetic through",
                "# GHZ S MA R 50",
                "1.0 0.0 0.0 0.5 -90.0 0.5 -90.0 0.0 0.0",
                "2.0 0.0 0.0 0.5 -90.0 0.5 -90.0 0.0 0.0",
            ]
        )
        ds = read_touchstone(text, ports=2)
        s = ds.points[0].s
        self.assertAlmostEqual(abs(s[1][0]), 0.5)
        self.assertAlmostEqual(math.degrees(cmath.phase(s[1][0])), -90.0)
        self.assertEqual(s[0][0], 0j)

    def test_db_format(self):
        text = "\n".join(
            [
                "# GHZ S DB R 50",
                "1.0 -20 0 -3.0103 -90 -3.0103 -90 -20 0",
                "2.0 -20 0 -3.0103 -90 -3.0103 -90 -20 0",
            ]
        )
        ds = read_touchstone(text, ports=2)
        s = ds.points[0].s
        self.assertAlmostEqual(abs(s[0][0]), 0.1, places=6)
        self.assertAlmostEqual(abs(s[1][0]), 10 ** (-3.0103 / 20), places=6)

    def test_mhz_ri_format(self):
        text = "\n".join(
            [
                "# MHZ S RI R 50",
                "1000 0 0 1 0 1 0 0 0",
                "2000 0 0 1 0 1 0 0 0",
            ]
        )
        ds = read_touchstone(text, ports=2)
        self.assertAlmostEqual(ds.points[0].freq_ghz, 1.0)
        self.assertAlmostEqual(abs(ds.points[0].s[1][0]), 1.0)

    def test_three_port_row_major_order(self):
        # 顺序：S11 S12 S13 S21 S22 S23 S31 S32 S33
        text = "\n".join(
            [
                "# GHZ S RI R 50",
                "1.0 0 0 0.3 0 0.4 0 0 0 0.5 0 0 0 0 0 0 0 0.6 0",
                "2.0 0 0 0.3 0 0.4 0 0 0 0.5 0 0 0 0 0 0 0 0.6 0",
            ]
        )
        ds = read_touchstone(text, ports=3)
        s = ds.points[0].s
        self.assertAlmostEqual(s[0][1].real, 0.3)
        self.assertAlmostEqual(s[0][2].real, 0.4)
        self.assertAlmostEqual(s[1][1].real, 0.5)
        self.assertAlmostEqual(s[2][2].real, 0.6)

    def test_incomplete_record_raises(self):
        text = "# GHZ S RI R 50\n1.0 0 0 1 0 0 0 0\n"
        with self.assertRaises(MetricError) as ctx:
            read_touchstone(text, ports=2)
        self.assertEqual(ctx.exception.code, "touchstone_incomplete_record")

    def test_non_monotonic_raises(self):
        text = "\n".join(
            [
                "# GHZ S RI R 50",
                "2.0 0 0 1 0 1 0 0 0",
                "1.0 0 0 1 0 1 0 0 0",
            ]
        )
        with self.assertRaises(MetricError) as ctx:
            read_touchstone(text, ports=2)
        self.assertEqual(ctx.exception.code, "touchstone_frequency_not_monotonic")


if __name__ == "__main__":
    unittest.main(verbosity=2)
