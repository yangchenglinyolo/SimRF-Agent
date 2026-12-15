"""ADS 侧环境适配器：生成 netlist、调用 hpeesofsim、解析 S 参数。

约束：
- 主项目 Python 不直接 import keysight；一律通过 ADS 自带 Python 子进程；
- ADS 对中文路径不友好，求解放在 ``D:/Users/admin/Desktop/com/srf/ads_work``，再复制回项目；
- 任何失败返回 INVALID 并记录原因，绝不生成占位 S 参数。
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.agent import design as design_mod
from tools.runtime_paths import work_root

ADS_PYTHON = Path(os.environ.get("RFDESIGNBENCH_ADS_PYTHON", r"D:/Program Files/Keysight/ADS2026/tools/python/python.exe"))
ADS_WORK_ROOT = Path(os.environ.get("RFDESIGNBENCH_ADS_WORK_ROOT", str(work_root()/"ads")))
RUNNER = Path(__file__).with_name("_ads_runner.py")

# 与 HFSS 基准使用同一材料参数，避免两套模型漂移。
SUBSTRATE = {
    "name": "Rogers RO4350B",
    "height_mm": 0.762,
    "permittivity": 3.66,
    "loss_tangent": 0.0037,
    "copper_thickness_mm": 0.035,
}

SWEEP_START_GHZ = 2.5
SWEEP_STOP_GHZ = 4.5
SWEEP_STEP_GHZ = 0.005  # 401 点
MIN_POINTS = 401
PORT_Z_OHM = 50.0


def build_netlist(params: dict[str, Any]) -> str:
    """生成 ADS netlist；几何全部来自 design.derive_layout。"""
    layout = design_mod.derive_layout(params)
    p = layout["params"]
    w50 = float(p["w50_mm"])
    w70 = float(p["w70_mm"])
    arm_len = float(layout["arm_len_mm"])
    out_len = float(layout["out_len_mm"])
    input_len = float(p["input_len_mm"])
    riser_len = float(p["ysep_mm"])
    resistor = float(p["resistor_ohm"])
    h = SUBSTRATE["height_mm"]
    er = SUBSTRATE["permittivity"]
    tan_d = SUBSTRATE["loss_tangent"]
    t = SUBSTRATE["copper_thickness_mm"]

    def mm(value: float) -> str:
        return f"{value:.6g} mm"

    lines = [
        "Options ResourceUsage=yes UseNutmegFormat=no EnableOptim=no",
        (
            f"model MSub1 MSUB H={mm(h)} Er={er:g} Mur=1 Cond=5.8E+7 "
            f"Hu=1.0e+36 mm T={mm(t)} TanD={tan_d:g}"
        ),
        f"Port:P1 N_in 0 Num=1 Z={PORT_Z_OHM:g} Ohm",
        f'MLIN:TL_in N_in N_split Subst="MSub1" W={mm(w50)} L={mm(input_len)}',
        (
            f'MTEE_ADS:Tee1 N_split N_top N_bot Subst="MSub1" '
            f'W1={mm(w50)} W2={mm(w70)} W3={mm(w70)}'
        ),
        # HFSS SplitBar 从中心 T 结延伸到 y=+/-ysep；这两段路径不能被省略。
        f'MLIN:TL_riser_top N_top N_top_elbow Subst="MSub1" W={mm(w70)} L={mm(riser_len)}',
        f'MLIN:TL_riser_bot N_bot N_bot_elbow Subst="MSub1" W={mm(w70)} L={mm(riser_len)}',
        f'MLIN:TL_top N_top_elbow N_arm_top Subst="MSub1" W={mm(w70)} L={mm(arm_len)}',
        f'MLIN:TL_bot N_bot_elbow N_arm_bot Subst="MSub1" W={mm(w70)} L={mm(arm_len)}',
        f'MLIN:TL_out_top N_arm_top N_out_top Subst="MSub1" W={mm(w50)} L={mm(out_len)}',
        f'MLIN:TL_out_bot N_arm_bot N_out_bot Subst="MSub1" W={mm(w50)} L={mm(out_len)}',
        f"R:R_iso N_arm_top N_arm_bot R={resistor:g} Ohm",
        f"Port:P2 N_out_top 0 Num=2 Z={PORT_Z_OHM:g} Ohm",
        f"Port:P3 N_out_bot 0 Num=3 Z={PORT_Z_OHM:g} Ohm",
        (
            'S_Param:SP1 CalcS=yes CalcY=no CalcZ=no SweepVar="freq" '
            'SweepPlan="SP1_stim" OutputPlan="SP1_Output"'
        ),
        (
            f"SweepPlan: SP1_stim Start={SWEEP_START_GHZ:g} GHz "
            f"Stop={SWEEP_STOP_GHZ:g} GHz Step={SWEEP_STEP_GHZ:g} GHz"
        ),
        'OutputPlan:SP1_Output Type="Output" UseEquationNestLevel=yes EquationNestLevel=2',
        "",
    ]
    return "\n".join(lines)


def _safe_ascii_name(name: str) -> str:
    cleaned = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "-_") else "_" for ch in name)
    return cleaned[:60] or "ads_run"


def _empty_result(params: dict[str, Any], reason: str, artifacts: dict[str, Any]) -> dict[str, Any]:
    return {
        "simulator": "ads",
        "model_revision": "microstrip_centerline_risers_v2",
        "model_limitations": ["Microstrip centerline approximation; bends, distributed resistor and connector parasitics are not fully modeled."],
        "device": "divider_3p5_wilkinson",
        "status": "INVALID",
        "reason": reason,
        "params": dict(params),
        "sweep_GHz": [SWEEP_START_GHZ, SWEEP_STOP_GHZ],
        "points": [],
        "port_names": [],
        "artifacts": artifacts,
        "finished_at": datetime.now(timezone.utc).isoformat(),
    }


def _validate(payload: dict[str, Any]) -> str | None:
    try:
        freq = payload.get("freq_GHz") or []
        if len(freq) < MIN_POINTS:
            return f"频点不足: {len(freq)} < {MIN_POINTS}"
        if any(not math.isfinite(f) for f in freq):
            return "频率含 NaN/Inf"
        if any(b <= a for a, b in zip(freq, freq[1:])):
            return "频率必须严格递增"
        if abs(freq[0] - SWEEP_START_GHZ) > 1e-8 or abs(freq[-1] - SWEEP_STOP_GHZ) > 1e-8:
            return "扫频范围不符"
        if max(b-a for a,b in zip(freq,freq[1:])) > SWEEP_STEP_GHZ + 1e-8:
            return "频率网格存在缺口"
        if len(payload.get("port_names") or []) != 3:
            return "端口数量不是 3"
        impedances = payload.get("port_z_ohm") or []
        if len(impedances) != 3 or any(not math.isfinite(z) or abs(z-PORT_Z_OHM)>1e-8 for z in impedances):
            return "端口参考阻抗必须均为 50 ohm"
        matrix = payload.get("s") or []
        if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
            return "S 参数矩阵必须为 3x3"
        for row in matrix:
            for column in row:
                if len(column) != len(freq):
                    return "S 参数点数与频率不一致"
                for point in column:
                    if len(point) != 2 or not all(math.isfinite(v) for v in point):
                        return "S 参数格式错误或包含 NaN/Inf"
    except (TypeError, ValueError, OverflowError):
        return "ADS 数据类型错误"
    return None


def run_ads(
    params: dict[str, Any],
    run_dir: Path | str,
    *,
    timeout_s: int = 900,
    tag: str = "ads",
) -> dict[str, Any]:
    """运行一次 ADS 仿真；返回统一结构，失败时 status=INVALID。"""
    run_dir = Path(run_dir)
    ads_dir = run_dir / "ads"
    ads_dir.mkdir(parents=True, exist_ok=True)
    netlist_text = build_netlist(params)
    (ads_dir / "netlist.net").write_text(netlist_text, encoding="utf-8")
    (ads_dir / "params.json").write_text(
        json.dumps(params, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    artifacts = {
        "netlist": str(ads_dir / "netlist.net"),
        "params": str(ads_dir / "params.json"),
        "result_json": str(ads_dir / "ads_result.json"),
        "solver_log": str(ads_dir / "solver_log.txt"),
    }

    if not ADS_PYTHON.exists():
        result = _empty_result(params, f"ADS Python 不存在: {ADS_PYTHON}", artifacts)
        (ads_dir / "ads_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    work_dir = ADS_WORK_ROOT / _safe_ascii_name(run_dir.name) / f"{tag}_{stamp}"
    work_dir.mkdir(parents=True, exist_ok=True)
    netlist_path = work_dir / "wilkinson.net"
    netlist_path.write_text(netlist_text, encoding="utf-8")
    result_path = work_dir / "result.json"
    spec_path = work_dir / "spec.json"
    spec = {
        "netlist_path": str(netlist_path),
        "output_dir": str(work_dir / "out"),
        "result_path": str(result_path),
        "dataset_block": "SP1.SP",
        "ports": 3,
    }
    spec_path.write_text(json.dumps(spec, ensure_ascii=False, indent=2), encoding="utf-8")

    started = time.time()
    try:
        environment = os.environ.copy()
        environment["HPEESOF_DIR"] = str(ADS_PYTHON.parents[2])
        proc = subprocess.run(
            [str(ADS_PYTHON), str(RUNNER), str(spec_path)],
            env=environment,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout_s, check=False,
        )
    except subprocess.TimeoutExpired:
        elapsed = round(time.time() - started, 3)
        (ads_dir / "solver_log.txt").write_text(
            f"ADS timeout after {timeout_s}s\n", encoding="utf-8"
        )
        result = _empty_result(params, f"ADS 求解超时 ({timeout_s}s)", artifacts)
        result["elapsed_s"] = elapsed
        (ads_dir / "ads_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    elapsed = round(time.time() - started, 3)
    log_text = (
        f"$ {ADS_PYTHON} {RUNNER} {spec_path}\n"
        f"[returncode] {proc.returncode}\n"
        f"[stdout]\n{proc.stdout}\n[stderr]\n{proc.stderr}\n"
    )
    (ads_dir / "solver_log.txt").write_text(log_text, encoding="utf-8")

    if proc.returncode != 0 or not result_path.exists():
        reason = (proc.stderr or proc.stdout or "ADS 子进程失败").strip().splitlines()
        result = _empty_result(
            params,
            "ADS 求解失败: " + (reason[-1] if reason else "未知原因"),
            artifacts,
        )
        result["elapsed_s"] = elapsed
        (ads_dir / "ads_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    if payload.get("status") != "OK":
        result = _empty_result(
            params, f"ADS dataset 解析失败: {payload.get('error', '未知')}", artifacts
        )
        result["elapsed_s"] = elapsed
        (ads_dir / "ads_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    invalid_reason = _validate(payload)
    if invalid_reason:
        result = _empty_result(params, invalid_reason, artifacts)
        result["elapsed_s"] = elapsed
        (ads_dir / "ads_result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return result

    points = []
    for idx, freq in enumerate(payload["freq_GHz"]):
        matrix = [
            [complex(payload["s"][i][j][idx][0], payload["s"][i][j][idx][1]) for j in range(3)]
            for i in range(3)
        ]
        points.append({"freq_GHz": float(freq), "s": matrix})

    dataset_path = Path(payload["dataset_path"])
    if dataset_path.exists():
        shutil.copy2(dataset_path, ads_dir / "ads_raw.ds")

    result = {
        "simulator": "ads",
        "model_revision": "microstrip_centerline_risers_v2",
        "model_limitations": ["Microstrip centerline approximation; bends, distributed resistor and connector parasitics are not fully modeled."],
        "device": "divider_3p5_wilkinson",
        "status": "VALID",
        "reason": "",
        "params": dict(params),
        "sweep_GHz": [SWEEP_START_GHZ, SWEEP_STOP_GHZ],
        "points": points,
        "port_names": payload.get("port_names", []),
        "port_z_ohm": payload.get("port_z_ohm", [PORT_Z_OHM] * 3),
        "point_count": len(points),
        "dataset_path": payload.get("dataset_path"),
        "dataset_block": payload.get("dataset_block"),
        "elapsed_s": elapsed,
        "work_dir": str(work_dir),
        "artifacts": artifacts,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "substrate": SUBSTRATE,
    }
    (ads_dir / "ads_result.json").write_text(
        json.dumps(_serializable(result), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return result


def _serializable(result: dict[str, Any]) -> dict[str, Any]:
    """把复数点阵转成 [re, im]，写入 JSON 供复核。"""
    out = dict(result)
    out["points"] = [
        {
            "freq_GHz": p["freq_GHz"],
            "s": [[[z.real, z.imag] for z in row] for row in p["s"]],
        }
        for p in result.get("points", [])
    ]
    return out


def load_ads_result(path: Path | str) -> dict[str, Any]:
    """读回 ads_result.json（点阵恢复为复数）。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for point in data.get("points", []):
        point["s"] = [[complex(re, im) for re, im in row] for row in point["s"]]
    return data
