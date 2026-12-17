"""HFSS 基准构建的公共工具。

设计原则：
1. 所有几何尺寸统一用 mm，材料参数显式写入，避免依赖 AEDT 默认库。
2. 每次运行保存 .aedt、设计变量 JSON、收敛/剖面/网格统计、消息日志和 S 参数。
3. 导体为实体铜（material=copper，solve_inside=False）；铜厚按叠层/任务指定，
   未指定时默认 35 um。二维面只允许用于集总端口激励边界，不能充当导体。
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from pathlib import Path

# PyAEDT 只通过 ANSYSEM_ROOTxxx 发现安装；本机安装在 D 盘。
_LOCAL_AEDT = r"D:\Program Files\ANSYS Inc\v261\AnsysEM"
if "ANSYSEM_ROOT261" not in os.environ and Path(_LOCAL_AEDT).exists():
    os.environ["ANSYSEM_ROOT261"] = _LOCAL_AEDT

AEDT_VERSION = os.environ.get("A1_AEDT_VERSION", "2026.1")
SUBSTRATE = {
    "name": "RO4350B",
    "permittivity": 3.66,
    "loss_tangent": 0.0037,
    "height_mm": 0.762,
    "copper_thickness_mm": 0.035,
}


def long_path(path: str | Path) -> str:
    """把路径转成 Windows 扩展长度形式，绕过 260 字符限制。

    项目交付目录含中文且层级较深，copy/哈希深层的 .aedtresults 时
    普通路径会报 WinError 3；``\\\\?\\`` 前缀只影响 I/O，不改变文件位置。
    """
    absolute = os.path.abspath(os.fspath(path))
    if os.name == "nt" and not absolute.startswith("\\\\?\\"):
        return "\\\\?\\" + absolute
    return absolute


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(long_path(path), "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: str | Path, payload) -> None:
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def assert_ascii_short_path(path: str | Path, *, max_len: int = 200) -> Path:
    """Ensure AEDT solve directories use short pure-ASCII Windows paths (<260 chars)."""
    resolved = Path(path).resolve()
    text = str(resolved)
    if not text.isascii():
        raise ValueError(f"HFSS working path must be pure ASCII: {text}")
    if len(text) > max_len:
        raise ValueError(f"HFSS working path exceeds {max_len} characters ({len(text)}): {text}")
    return resolved


def launch_hfss(design_name: str, *, retries: int = 3, retry_delay_s: float = 3.0):
    """Launch HFSS DrivenModal with bounded retry against PyAEDT 1.9.0 gRPC startup glitches."""
    from ansys.aedt.core import Hfss

    attempts = max(1, int(retries))
    last_exc: Exception | None = None
    for attempt in range(1, attempts + 1):
        app = None
        try:
            app = Hfss(
                design=design_name,
                solution_type="DrivenModal",
                version=AEDT_VERSION,
                non_graphical=True,
                new_desktop=True,
                close_on_exit=True,
            )
            app.modeler.model_units = "mm"
            return app
        except Exception as exc:
            last_exc = exc
            if app is not None:
                try:
                    app.release_desktop(close_projects=True, close_desktop=True)
                except Exception:
                    pass
            if attempt < attempts:
                time.sleep(float(retry_delay_s))
    raise RuntimeError(f"Failed to launch HFSS design {design_name!r} after {attempts} attempts: {last_exc}") from last_exc


def ensure_substrate(app) -> None:
    materials = app.materials
    if not materials.exists_material(SUBSTRATE["name"]):
        material = materials.add_material(SUBSTRATE["name"])
    else:
        material = materials[SUBSTRATE["name"]]
    # 同名材料可能已存在，但其 Dk/tanD 不一定与本项目模型一致。
    material.permittivity = SUBSTRATE["permittivity"]
    material.dielectric_loss_tangent = SUBSTRATE["loss_tangent"]


def create_substrate(app, x0: float, y0: float, x1: float, y1: float):
    h = SUBSTRATE["height_mm"]
    return app.modeler.create_box(
        [x0, y0, -h],
        [x1 - x0, y1 - y0, h],
        name="Substrate",
        material=SUBSTRATE["name"],
    )


def create_ground(app, x0: float, y0: float, x1: float, y1: float):
    h = SUBSTRATE["height_mm"]
    return app.modeler.create_rectangle(
        "XY",
        [x0, y0, -h],
        [x1 - x0, y1 - y0],
        name="Ground",
    )


def create_airbox(
    app,
    outer,
    substrate_span,
    extra_objects: list[str] | None = None,
    *,
    subtract_all_model_solids: bool = True,
    flush_planes: set[tuple[int, float]] | None = None,
):
    """创建包住基板与导体的空气盒，并从空气盒中挖掉物理实体体积。

    outer = (x0, y0, z0, x1, y1, z1)；substrate_span 用来确认基板在内部。
    默认减去所有 ``is_model=True`` 的实体（含基板、次级介质、copper 与 pec，自动跳过
    ``is_model=False`` 的局部网格加密盒），避免漏减 PEC 或多层介质导致实体重叠。
    """
    x0, y0, z0, x1, y1, z1 = outer
    air = app.modeler.create_box(
        [x0, y0, z0],
        [x1 - x0, y1 - y0, z1 - z0],
        name="AirBox",
        material="vacuum",
    )

    def _is_model_solid(name: str) -> bool:
        if name == air.name or name not in app.modeler.object_names:
            return False
        obj = app.modeler[name]
        return str(getattr(obj, "object_type", "")).lower() == "solid" and bool(getattr(obj, "is_model", True))

    if subtract_all_model_solids:
        auto_solids = [name for name in app.modeler.object_names if _is_model_solid(name)]
        candidates = ["Substrate"] + list(extra_objects or []) + auto_solids
    else:
        copper = [
            name
            for name in app.modeler.object_names
            if _is_model_solid(name) and str(getattr(app.modeler[name], "material_name", "")).lower() == "copper"
        ]
        candidates = ["Substrate"] + list(extra_objects or []) + copper
    to_subtract = list(dict.fromkeys(name for name in candidates if _is_model_solid(name)))
    if to_subtract and not app.modeler.subtract(air.name, to_subtract, keep_originals=True):
        raise RuntimeError("空气盒布尔减法失败")
    # 内部穿孔面的中心可能没有原生几何解。直接在六个外平面的中点按对象查询。
    cx, cy, cz = (x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2
    flush_set = {(int(a), round(float(c), 4)) for (a, c) in (flush_planes or set())}
    dx, dy, dz = float(x1 - x0), float(y1 - y0), float(z1 - z0)
    targets = [
        (0, float(x0), (x0, cy, cz), dy * dz),
        (0, float(x1), (x1, cy, cz), dy * dz),
        (1, float(y0), (cx, y0, cz), dx * dz),
        (1, float(y1), (cx, y1, cz), dx * dz),
        (2, float(z0), (cx, cy, z0), dx * dy),
        (2, float(z1), (cx, cy, z1), dx * dy),
    ]
    if flush_set:
        air_faces = list(getattr(app.modeler[air.name], "faces", []) or [])
        faces: list[int] = []
        for axis_idx, coord, midpt, exp_area in targets:
            is_flush = (axis_idx, round(coord, 4)) in flush_set
            if not is_flush:
                fid = app.modeler.get_faceid_from_position(list(midpt), assignment=air.name, units="mm")
                if fid is not None and int(fid) > 0:
                    faces.append(int(fid))
                    continue
            for f in air_faces:
                verts = list(getattr(f, "vertices", []) or [])
                if verts:
                    on_plane = all(abs(float(v.position[axis_idx]) - coord) <= 1e-3 for v in verts)
                else:
                    on_plane = abs(float(f.center[axis_idx]) - coord) <= 1e-3
                if on_plane and (is_flush or abs(float(f.area) - exp_area) <= 0.01 * max(exp_area, 1e-6)):
                    faces.append(int(f.id))
        faces = list(dict.fromkeys(fid for fid in faces if fid > 0))
        if len(faces) < 4:
            raise RuntimeError(f"空气盒外表面不足 (flush={sorted(flush_set)}, faces={faces})")
    else:
        points = [t[2] for t in targets]
        faces = [app.modeler.get_faceid_from_position(list(p), assignment=air.name, units="mm") for p in points]
        if any(face is None or int(face) <= 0 for face in faces) or len(set(faces)) != 6:
            air_faces = list(getattr(app.modeler[air.name], "faces", []) or [])
            fallback_ids: list[int] = []
            diag: list[str] = []
            for axis_idx, coord, _midpt, exp_area in targets:
                matched = [
                    f for f in air_faces
                    if abs(float(f.center[axis_idx]) - coord) <= 1e-3
                    and abs(float(f.area) - exp_area) <= 0.01 * max(exp_area, 1e-6)
                ]
                if matched:
                    fallback_ids.append(int(matched[0].id))
                else:
                    diag.append(f"axis={axis_idx} coord={coord:.4f} exp_area={exp_area:.2f} unmatched")
            if len(fallback_ids) == 6 and len(set(fallback_ids)) == 6 and all(fid > 0 for fid in fallback_ids):
                faces = fallback_ids
            else:
                raise RuntimeError(
                    f"未识别到六个独立的空气盒外表面，无法赋辐射边界 (faces={faces}, fallback={fallback_ids}, diag={diag})"
                )
    if not app.assign_radiation_boundary_to_faces([int(face) for face in faces], name="Radiation"):
        raise RuntimeError("HFSS 辐射边界赋值失败")
    return air


def create_non_model_mesh_box(
    app,
    name: str,
    origin_mm: list[float] | tuple[float, float, float],
    size_mm: list[float] | tuple[float, float, float],
    max_length_mm: float,
    *,
    maximum_elements: int = 80000,
    require_z_overlap: tuple[float, float] | None = None,
):
    """Create an HFSS Non Model local mesh refinement box (PyAEDT 1.9.0 requires .is_model = False)."""
    if len(origin_mm) != 3 or len(size_mm) != 3:
        raise ValueError("origin_mm and size_mm must be 3-element coordinates")
    dx, dy, dz = (float(v) for v in size_mm)
    if dx <= 0 or dy <= 0 or dz <= 0 or float(max_length_mm) <= 0:
        raise ValueError(f"Non-positive mesh box dimension or max_length_mm for {name}")
    z0 = float(origin_mm[2])
    if require_z_overlap is not None:
        lo, hi = min(float(require_z_overlap[0]), float(require_z_overlap[1])), max(
            float(require_z_overlap[0]), float(require_z_overlap[1])
        )
        if z0 + dz < lo - 1e-6 or z0 > hi + 1e-6:
            raise ValueError(
                f"Mesh box {name} Z-span [{z0}, {z0 + dz}] does not intersect target layer [{lo}, {hi}]"
            )
    m = app.modeler
    box_obj = m.create_box(
        [float(origin_mm[0]), float(origin_mm[1]), z0],
        [dx, dy, dz],
        name=name,
        material="vacuum",
    )
    # PyAEDT 1.9.0 Object3d ignores `.model = False`; `.is_model = False` sets Non Model properly.
    m[box_obj.name].is_model = False
    mop = app.mesh.assign_length_mesh(
        [box_obj.name],
        inside_selection=True,
        maximum_length=float(max_length_mm),
        maximum_elements=int(maximum_elements),
        name=f"Mesh_{name}",
    )
    if not mop:
        raise RuntimeError(f"Failed to assign local mesh operation {name}")
    return box_obj


def assign_conductor(app, objects: list[str], record: dict) -> None:
    """Promote any legacy sheet to solid copper; never silently fall back to PEC."""
    for name in objects:
        obj = app.modeler[name]
        if str(obj.object_type).lower() == "sheet":
            direction = -SUBSTRATE["copper_thickness_mm"] if name == "Ground" else SUBSTRATE["copper_thickness_mm"]
            if not app.modeler.sweep_along_vector(name, [0,0,direction]):
                raise RuntimeError("failed to make solid copper: " + name)
            obj = app.modeler[name]
        if str(obj.object_type).lower() != "solid":
            raise RuntimeError("conductor is not a solid: " + name)
        obj.material_name = "copper"
        # PyAEDT 1.9.0 raises GrpcApiError when toggling solve_inside on PEC; set only for copper.
        if str(obj.material_name).lower() != "pec":
            obj.solve_inside = False
    record.update({"conductor_model":"solid_copper", "model_revision":"solid_copper_v3",
                   "copper_thickness_mm":SUBSTRATE["copper_thickness_mm"],
                   "objects":list(objects)})


def create_lumped_port(app, name, x, y_center, width, z_bottom=None, z_top=None):
    """集总端口片：从参考地跨到信号导体。

    z_bottom/z_top 显式给出端口片的上下沿。实体铜模型里信号导体占据
    z=0..35 um，端口片必须跨到铜顶面，否则只与导体共边，HFSS 会把端口
    当成悬空片。
    """
    h = SUBSTRATE["height_mm"]
    if z_bottom is None:
        z_bottom = -h
    if z_top is None:
        z_top = SUBSTRATE["copper_thickness_mm"]
    sheet = app.modeler.create_rectangle(
        "YZ",
        [x, y_center - width / 2.0, z_bottom],
        [width, z_top - z_bottom],
        name=f"{name}_sheet",
    )
    port = app.lumped_port(
        sheet.name,
        integration_line=[
            [x, y_center, z_bottom],
            [x, y_center, z_top],
        ],
        impedance=50,
        name=name,
        renormalize=True,
    )
    return sheet, port


def create_lumped_rlc_sheet(app, name, x0, x1, y0, y1, resistance):
    z = SUBSTRATE["copper_thickness_mm"]
    sheet = app.modeler.create_rectangle(
        "XY",
        [x0, y0, z],
        [x1 - x0, y1 - y0],
        name=name,
    )
    app.assign_lumped_rlc_to_sheet(
        sheet.name,
        start_direction=[[0.5 * (x0 + x1), y0, z], [0.5 * (x0 + x1), y1, z]],
        rlc_type="Serial",
        resistance=resistance,
        name=name,
    )
    return sheet


def configure_setup(
    app,
    center_ghz=3.5,
    start_ghz=2.5,
    stop_ghz=4.5,
    points=401,
    max_passes=10,
    sweep_type="Interpolating",
    *,
    max_delta_s=0.02,
    adaptive_freqs_ghz=None,
):
    setup = app.create_setup(
        name="Setup1",
        Frequency=f"{center_ghz}GHz",
        MaximumPasses=max_passes,
        MinimumConvergedPasses=2,
        MaxDeltaS=float(max_delta_s),
    )
    if adaptive_freqs_ghz and len(adaptive_freqs_ghz) >= 2:
        setup.enable_adaptive_setup_multifrequency(
            frequencies=[f"{float(f):g}GHz" for f in adaptive_freqs_ghz],
            max_delta_s=float(max_delta_s),
        )
        setup.update()
    sweep = app.create_linear_count_sweep(
        setup="Setup1",
        unit="GHz",
        start_frequency=start_ghz,
        stop_frequency=stop_ghz,
        num_of_freq_points=points,
        name="Sweep1",
        save_fields=False,
        sweep_type=sweep_type,
        interpolation_tol=0.5,
        interpolation_max_solutions=250,
    )
    return setup, sweep


def apply_farfield_sources(app, sources: dict[str, tuple[str, str]]) -> bool:
    """Explicitly configure multi-port excitation amplitudes/phases before far-field export."""
    if not app.edit_sources(sources):
        raise RuntimeError(f"HFSS edit_sources failed: {sources}")
    return True


def native_sweeps(app, setup_name="Setup1"):
    """Read the active AEDT tree. Reopened SweepHFSS wrappers can reset Type to Interpolating."""
    setup = app.odesign.GetChildObject("Analysis").GetChildObject(setup_name)
    fields = {"Type": "Type", "RangeStart": "Start", "RangeEnd": "Stop", "RangeCount": "Count", "Enabled": "Enabled"}
    result = {}
    for name in setup.GetChildNames():
        sweep = setup.GetChildObject(name)
        properties = set(sweep.GetPropNames())
        settings = {key: sweep.GetPropValue(prop) if prop in properties else None for key, prop in fields.items()}
        count = str(settings["RangeCount"])
        settings["RangeCount"] = int(count) if count.isdecimal() else None
        enabled = str(settings["Enabled"]).casefold()
        settings["Enabled"] = {"true": True, "false": False}.get(enabled)
        result[name] = settings
    return result


def collect_messages(app) -> list[str]:
    """读取 AEDT 消息管理器；非图形模式下 PyAEDT logger 可能为空。"""
    messages: list[str] = []
    errors: list[str] = []
    for project, design in (("", ""), (app.project_name, app.design_name)):
        try:
            messages.extend(str(m) for m in app.odesktop.GetMessages(project, design, 0))
        except Exception as exc:
            errors.append(f"{type(exc).__name__}: {exc}")
    # 去重但保留顺序
    seen = set()
    unique = []
    for message in messages:
        if message not in seen:
            seen.add(message)
            unique.append(message)
    if errors:
        unique.append("[message_export_warnings] " + " | ".join(errors))
    return unique


def _write_messages(app, path: Path) -> None:
    messages = collect_messages(app)
    if not messages:
        messages = ["[message_export_empty] AEDT 未返回消息"]
    Path(path).write_text("\n".join(messages) + "\n", encoding="utf-8")


def _export_support_files(app, run_dir: Path) -> dict:
    artifacts = {}
    try:
        profile = app.export_profile("Setup1", output_file=str(run_dir / "solver_profile.prof"))
        artifacts["solver_profile"] = str(profile)
    except Exception as exc:
        artifacts["solver_profile_error"] = f"{type(exc).__name__}: {exc}"
    try:
        convergence = app.export_convergence("Setup1", output_file=str(run_dir / "convergence.prop"))
        artifacts["convergence"] = str(convergence)
    except Exception as exc:
        artifacts["convergence_error"] = f"{type(exc).__name__}: {exc}"
    try:
        mesh = app.export_mesh_stats("Setup1", output_file=str(run_dir / "mesh_stats.txt"))
        artifacts["mesh_stats"] = str(mesh)
    except Exception as exc:
        artifacts["mesh_stats_error"] = f"{type(exc).__name__}: {exc}"
    _write_messages(app, run_dir / "solver_log.txt")
    return artifacts


def converge_text(path: Path) -> dict:
    """从 HFSS 收敛文件提取每一轮的 delta S，供有效性判定使用。"""
    if not path.exists():
        return {"available": False}
    text = path.read_text(encoding="utf-8", errors="replace")
    numbers = re.findall(r"([0-9]+\.[0-9]+[eE][+-]?[0-9]+|[0-9]+\.[0-9]+)", text)
    return {
        "available": True,
        "raw_excerpt": text[:4000],
        "numeric_tokens": numbers[:200],
    }


def export_solved_touchstone(
    app,
    output: Path,
    sweep: str,
    *,
    renormalization: bool = True,
    impedance: float = 50,
) -> str:
    """Only replace an export after AEDT confirms a new, nonempty file at the requested path."""
    output = Path(output).resolve()
    with TemporaryDirectory(prefix="ts_", dir=output.parent) as folder:
        staged = Path(folder) / output.name
        export_kwargs: dict[str, object] = {
            "setup": "Setup1",
            "sweep": sweep,
            "output_file": str(staged),
            "renormalization": bool(renormalization),
        }
        if renormalization:
            export_kwargs["impedance"] = impedance
        receipt = app.export_touchstone(**export_kwargs)
        if (
            not receipt
            or isinstance(receipt, (str, os.PathLike)) and Path(receipt).resolve() != staged.resolve()
            or not staged.is_file()
            or not staged.stat().st_size
        ):
            raise RuntimeError(f"HFSS Touchstone export failed for {sweep}: {output.name}")
        staged.replace(output)
    return str(output)


_TRANSIENT_SOLVE_MARKERS = (
    "file transfer failed",
    "failed to copy local file",
    "unable to copy",
)


def _analyze_with_transient_retry(
    app,
    setup_name: str,
    analyze_kwargs: dict,
    run_dir: Path,
    project_path: Path,
    transient_retries: int,
) -> tuple[bool, int]:
    """Run analyze_setup and retry only on fresh local file-transfer transient errors after cleaning solution."""
    solved = False
    attempts = 0
    max_retries = max(0, int(transient_retries))
    for attempt in range(max_retries + 1):
        attempts = attempt + 1
        prev_count = len(collect_messages(app))
        solved = bool(app.analyze_setup(setup_name, blocking=True, **analyze_kwargs))
        if solved:
            break
        all_msgs = collect_messages(app)
        fresh_msgs = all_msgs[prev_count:] or all_msgs
        fresh_text = "\n".join(fresh_msgs).lower()
        is_transient = any(marker in fresh_text for marker in _TRANSIENT_SOLVE_MARKERS)
        if not is_transient or attempt >= max_retries:
            break
        cleanup = getattr(app, "cleanup_solution", None)
        if callable(cleanup):
            try:
                cleanup()
            except Exception:
                pass
        try:
            app.save_project(str(project_path))
        except Exception:
            pass
        time.sleep(2.0)
    return solved, attempts


def solve_and_export(
    app,
    run_dir: Path,
    touchstone_name: str,
    design_payload: dict,
    project_stem: str = "project",
    solver_timeout_s: int = 3600,
    hpc_tasks: int | None = None,
    hpc_cores: int | None = None,
    setup_tasks: int | None = None,
    touchstone_renormalize: bool = True,
    transient_retries: int = 1,
) -> dict:
    assert_ascii_short_path(run_dir, max_len=220)
    run_dir.mkdir(parents=True, exist_ok=True)
    project_path = run_dir / f"{project_stem}.aedt"
    app.save_project(str(project_path))

    # AEDT 的 HPC 字段语义：cores 是**总核数**（license 按总核数计），
    # tasks 是并行任务数，每个任务分到 cores/tasks 个核。
    # 8 个 HPC Parallel 授权 → cores 最多 8；10、30 都会触发 license 终止。
    # 自适应阶段只有一个解在算，多任务没有并行收益，固定 tasks=1 把 8 核都给它；
    # 扫频阶段才按 tasks 分发频点。
    hpc_base = {}
    if hpc_cores or hpc_tasks:
        hpc_base = {"use_auto_settings": False}
        if hpc_cores:
            hpc_base["cores"] = hpc_cores
    setup_kwargs = dict(hpc_base)
    sweep_kwargs = dict(hpc_base)
    if setup_tasks:
        # DDM：自适应阶段也分域（tasks=setup_tasks），每域内存约 1/tasks
        setup_kwargs["tasks"] = setup_tasks
    elif hpc_tasks:
        if hpc_cores and hpc_tasks > hpc_cores:
            raise ValueError("HPC tasks 不能大于总核数 cores：每个任务至少 1 核")
        setup_kwargs["tasks"] = 1
        sweep_kwargs["tasks"] = hpc_tasks
    solved, setup_attempts = _analyze_with_transient_retry(
        app, "Setup1", setup_kwargs, run_dir, project_path, transient_retries
    )

    setup_object = next((s for s in app.setups if s.name == "Setup1"), None)
    result = {
        "solved": bool(solved),
        "setup_solved_flag": bool(getattr(setup_object, "is_solved", False)),
        "setup_attempts": setup_attempts,
        "hpc": {"cores": hpc_cores, "setup_tasks": 1,
                "sweep_tasks": hpc_tasks},
    }
    if not solved:
        _write_messages(app, run_dir / "solver_log.txt")
        raise RuntimeError("HFSS analyze_setup 返回失败")

    # 自适应求解只保证 Setup1；频率扫描是 Optimetrics 中的单独求解项。
    sweep_solved, sweep_attempts = _analyze_with_transient_retry(
        app, "Sweep1", sweep_kwargs, run_dir, project_path, transient_retries
    )
    result["sweep_solved"] = bool(sweep_solved)
    result["sweep_attempts"] = sweep_attempts
    if not sweep_solved:
        _write_messages(app, run_dir / "solver_log.txt")
        raise RuntimeError("HFSS 频率扫描求解失败")

    support = _export_support_files(app, run_dir)
    result.update(support)

    touchstone_path = run_dir / touchstone_name
    result["touchstone_export"] = export_solved_touchstone(
        app, touchstone_path, "Sweep1", renormalization=touchstone_renormalize
    )

    app.save_project(str(project_path))
    result["touchstone_sha256"] = sha256_file(touchstone_path)
    result["project_sha256"] = sha256_file(project_path)
    result["design_payload"] = design_payload
    write_json(run_dir / "design_variables.json", design_payload)
    (run_dir / "touchstone_sha256.txt").write_text(
        f"{result['touchstone_sha256']}  {touchstone_name}\n", encoding="utf-8"
    )
    write_json(run_dir / "run_summary.json", result)
    return result


def publish_artifacts(
    work_dir: Path,
    final_dir: Path,
    project_stem: str,
    touchstone_name: str,
    extra_files: list[str] | None = None,
) -> list[str]:
    """把 ASCII 工作目录里的求解产物复制到中文工作区。

    HFSS 2026.1 在包含中文的工程路径下会把临时结果复制失败，因此求解必须在
    ASCII 目录完成；最终证据仍放回仓库约定目录。
    """
    final_dir.mkdir(parents=True, exist_ok=True)
    names = [
        f"{project_stem}.aedt",
        touchstone_name,
        "solver_log.txt",
        "design_variables.json",
        "touchstone_sha256.txt",
        "run_summary.json",
        "convergence.prop",
        "solver_profile.prof",
        "mesh_stats.txt",
    ]
    if extra_files:
        names.extend(extra_files)
    results = work_dir / f"{project_stem}.aedtresults"
    destination = final_dir / results.name
    same_results = False
    if results.is_dir() and destination.exists() and results.resolve() != destination.resolve():
        def tree_hashes(root):
            return {p.relative_to(root).as_posix():sha256_file(p)
                    for p in root.rglob('*') if p.is_file()
                    and p.suffix.lower() not in {'.semaphore','.lock','.lck'}}
        if tree_hashes(results) != tree_hashes(destination):
            raise FileExistsError(f"different native results already archived: {destination}")
        same_results = True
    copied = []
    missing = []
    for name in dict.fromkeys(names):
        source = work_dir / name
        if not source.exists():
            missing.append(name)
            continue
        target = final_dir / name
        if source.resolve() != target.resolve():
            shutil.copy2(long_path(source), long_path(target))
        copied.append(str(target))
    if results.is_dir() and results.resolve() != (final_dir / results.name).resolve():
        if not same_results:
            # 目标目录位于项目中文长路径下，必须用扩展长度路径复制深层结果。
            shutil.copytree(long_path(results), long_path(destination),
                            ignore=shutil.ignore_patterns('*.semaphore','*.lock','*.lck'))
        copied.append(str(destination))
    manifest = {"source":str(work_dir), "files":{
        str(Path(p).relative_to(final_dir)): sha256_file(p) for p in copied if Path(p).is_file()},
        "native_results_present":(final_dir / results.name).is_dir(),
        "excluded_runtime_locks":["*.semaphore","*.lock","*.lck"],
        "missing_optional_files":missing}
    write_json(final_dir / "publication_manifest.json",manifest)
    (final_dir / "path_note.txt").write_text(
        "HFSS 2026.1 cannot reliably solve a project located on a non-ASCII path "
        "(the result copy step fails). This baseline was solved in the ASCII "
        f"working directory {work_dir} and the artifacts above were published here. "
        "To reproduce, copy the .aedt to an ASCII path before solving.\n",
        encoding="utf-8",
    )
    return copied
