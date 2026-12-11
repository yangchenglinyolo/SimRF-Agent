"""Device-specific port contracts and size synthesis for passive microwave networks."""
import math
import re

from src.emdesignarena.predesign.transmission_line import positive, width_for_impedance, wilkinson
from . import builder, synthesis

from . import single_stub

LAYOUTS = {
    "single_stub": (single_stub.TOPOLOGY, single_stub.PARAMETERS),
    "branchline": (builder.TOPOLOGY, tuple(builder.PARAMETERS)),
    "wilkinson": ("single_section_microstrip_wilkinson", ("w50_mm", "w70_mm", "arm_end_x_mm", "ysep_mm")),
    "wilkinson_1to4": ("single_section_microstrip_wilkinson_1to4",
                      ("feed_width_mm", "branch_width_mm", "stage1_arm_length_mm", "stage2_arm_length_mm",
                       "center_frequency_ghz")),
    "rat_race": ("single_section_microstrip_rat_race", ("radius_mm", "ring_width_mm", "feed_width_mm", "feed_length_mm")),
    "quarter_wave_transformer": ("single_section_microstrip_qwt", ("section_width_mm", "section_length_mm", "feed_width_mm", "feed_length_mm")),
}

NATIVE_STACK = {"f0_ghz": 3.5, "reference_ohm": 50, "height_mm": .762, "er": 3.66}
SIZING_FIELDS = (*NATIVE_STACK, "load_ohm")


FAMILIES = {
    "single_stub": {"native_build": False, "name": "开路单支节匹配网络", "ports": 2,
                    "native_center_ghz": 2.4, "native_band_ghz": None,
                    "port_roles": {"P1": "source", "P2": "load"}, "phase_target": None},
    "branchline": {"native_build": True, "name": "90° 分支线电桥", "ports": 4, "native_band_ghz": [3.1, 3.9],
                  "port_roles": {"P1": "input", "P2": "through", "P3": "coupled", "P4": "isolated"},
                  "phase_target": "arg(S21/S31) = +90 deg", "protocol": "phase0/evaluation_protocol.json"},
    "wilkinson": {"native_build": True, "name": "二路等分 Wilkinson 功分器", "ports": 3, "native_band_ghz": [3.325, 3.675],
                  "port_roles": {"P1": "input", "P2": "output", "P3": "output"},
                  "phase_target": "arg(S21/S31) = 0 deg (soft); output isolation S23",
                  "protocol": "benchmarks/tasks/divider_3p5_wilkinson.json"},
    "wilkinson_1to4": {"native_build": True, "name": "一分四 Wilkinson 功分器", "ports": 5, "outputs": 4,
                      "native_center_ghz": 2.45, "native_band_ghz": [2.4, 2.5],
                      "port_roles": {"P1": "input", "P2": "output", "P3": "output", "P4": "output", "P5": "output"},
                      "phase_target": "In-phase P2–P5; isolation between all six output pairs"},
    "rat_race": {"native_build": True, "name": "180° 环形电桥", "ports": 4, "native_band_ghz": [3.325, 3.675],
                 "port_roles": {"P1": "difference", "P2": "output", "P3": "sum", "P4": "output"},
                 "phase_target": "P1 excitation: opposite-phase P2/P4; P3 excitation: in-phase P2/P4",
                 "protocol": "runs/rf_agent/rat_race/rr35_native_01/protocol.json"},
    "quarter_wave_transformer": {"native_build": True, "name": "四分之一波阻抗变换器", "ports": 2, "native_band_ghz": [2.352, 2.448],
                                "port_roles": {"P1": "source", "P2": "load"}, "phase_target": None},
}


def native_stack(device):
    return {**NATIVE_STACK, "f0_ghz": FAMILIES[device].get("native_center_ghz", NATIVE_STACK["f0_ghz"])}


def native_band(device, f0_ghz=None):
    if device == "wilkinson_1to4" and f0_ghz is not None:
        adapter = native_module(device)
        lower, upper = adapter.CENTER_RANGE_GHZ
        return adapter.protocol_for(f0_ghz)["band_ghz"] if lower <= f0_ghz <= upper else None
    return FAMILIES[device]["native_band_ghz"]


def catalog():
    rows = [{**spec, "device": key, "operations": ["size"] +
             (["build", "evaluate", "feedback"] if spec.get("native_build") else [])}
            for key, spec in FAMILIES.items()]
    for row in rows:
        if row["device"] == "single_stub":
            row["operations"].append("validate_geometry")
        if row["device"] == "wilkinson_1to4":
            row["native_center_range_ghz"] = list(native_module(row["device"]).CENTER_RANGE_GHZ)
    return {"devices": rows}


def sizing_request(task):
    """Decode unambiguous text using the same specification rules as the design conversation."""
    from .conversation import _check, _family, _fields, _normalized

    text = _normalized(task).strip()
    device = _family(text)
    if device is None:
        raise ValueError("请指定用于解析综合的拓扑，例如分支线、Wilkinson 功分器或 180° 环形电桥")
    spec, dimensions = _fields(text, device)
    _check(spec, device, text)
    if "band" in spec:
        raise ValueError("尺寸综合需要一个中心频率。请以结构化 f0_ghz 指定")
    if dimensions:
        raise ValueError("指定几何尺寸请使用 rf_design_turn")
    if "max_repairs" in spec:
        raise ValueError("修正预算请通过求解入口指定")
    if spec.get("material", "ro4350b") != "ro4350b" and not {"height_mm", "er"} <= spec.keys():
        raise ValueError("请显式指定所选基板的介电常数和板厚")
    for name in SIZING_FIELDS:
        if name in spec:
            positive(**{name: spec[name]})
    result = {name: spec[name] for name in (*SIZING_FIELDS, "material") if name in spec}
    return {"device": device, **result}


def check_native_task(device, text, *, max_repairs=None):
    """Validate every explicit fixed-template requirement before queuing a legacy design."""
    from .conversation import _check, _family, _fields, _normalized

    if not FAMILIES[device].get("native_build"):
        band = None
    else:
        band = FAMILIES[device]["native_band_ghz"]
    if not band:
        raise ValueError("该拓扑目前只有尺寸计算入口")
    if not text:
        return
    normalized = _normalized(text)
    if re.search(r"(?:不要|不用|无需|不必|先别|暂缓|暂时不|暂不|先不)[^，,。；;]{0,14}(?:求解|仿真)|只(?:需|要|做|看)(?:预览|尺寸|候选|建模)", normalized):
        raise ValueError("任务原文只要求预览或暂缓求解，请用 size 或 chat")
    named = _family(normalized)
    if named is not None and named != device:
        raise ValueError("原文器件与所选 HFSS 模板不一致")
    spec, dimensions = _fields(normalized, device)
    _check(spec, device, normalized)
    template = native_stack(device)
    if spec.get("material", "ro4350b") != "ro4350b" or any(
        name in spec and spec[name] != value for name, value in template.items()
    ):
        raise ValueError(
            f"此 HFSS 模板使用 {template['f0_ghz']:g} GHz、50 Ω、RO4350B 与 0.762 mm 基板。"
            "所请求的规格可先通过 chat 或 size 生成候选。"
        )
    if dimensions or spec.get("geometry_locked"):
        raise ValueError("固定模板 design 入口不能应用指定尺寸。请用 RF-Agent.cmd chat 或 standalone --ir")
    if "max_repairs" in spec and spec["max_repairs"] != max_repairs:
        raise ValueError("文本修正预算与作业参数不一致。请用 --max-repairs 显式指定")


def equal_tree_sizing(outputs, f0_ghz, height_mm=.762, er=3.66, reference_ohm=50):
    """Centerline dimensions for single-section Wilkinson cells in a balanced binary tree."""
    if isinstance(outputs, bool) or not isinstance(outputs, int) or outputs < 2 or outputs & (outputs - 1):
        raise ValueError("树形 Wilkinson 解析尺寸需要 2 的整数次幂个输出")
    positive(f0_ghz=f0_ghz, reference_ohm=reference_ohm, height_mm=height_mm, er=er)
    if er < 1:
        raise ValueError("Relative permittivity must be at least 1")
    calculated = wilkinson(f0_ghz * 1e9, height_mm, er, reference_ohm)
    branch_length = round(calculated["branch_length_mm"], 1)
    if branch_length <= 0:
        raise ValueError("Wilkinson geometry collapses on this grid")
    feed, branch = (dict(line, width_mm=round(line["width_mm"], 1))
                    for line in (calculated["feed"], calculated["branch"]))
    return {
        "status": "CANDIDATE", "notice": synthesis.NOTICE, "output_count": outputs, "f0_ghz": f0_ghz,
        "feed": feed, "branch": branch,
        "quarter_wave_centerline_mm": calculated["branch_length_mm"],
        "isolation_resistance_ohm": calculated["isolation_resistance_ohm"],
        "stages": [
            {"stage": stage, "divider_count": 2 ** (stage - 1), "arm_count": 2**stage,
             "centerline_arm_length_mm": branch_length, "branch_width_mm": branch["width_mm"],
             "isolation_resistance_ohm": calculated["isolation_resistance_ohm"]}
            for stage in range(1, outputs.bit_length())
        ],
    }


def size_device(device, f0_ghz=None, reference_ohm=50, height_mm=.762, er=3.66, load_ohm=None, *, allow_archive=True, material=None):
    """Analytical geometry for a specified stack. A calibrated native template has a fixed stack."""
    if device not in FAMILIES:
        raise ValueError(f"Unknown device family: {device}")
    template = native_stack(device)
    if f0_ghz is None:
        f0_ghz = template["f0_ghz"]
    positive(f0_ghz=f0_ghz, reference_ohm=reference_ohm, height_mm=height_mm, er=er)
    if er < 1:
        raise ValueError("Relative permittivity must be at least 1")
    if load_ohm is not None and device not in ("quarter_wave_transformer", "single_stub"):
        raise ValueError("Only the two-port transformer takes a load impedance")
    stack = {"height_mm": height_mm, "permittivity": er}
    if material is not None:
        stack["material"] = material
    supplied = {"f0_ghz": f0_ghz, "reference_ohm": reference_ohm, "height_mm": height_mm, "er": er}
    band = native_band(device, f0_ghz)
    if device == "wilkinson_1to4":
        template["f0_ghz"] = f0_ghz
    native = supplied == template and material in (None, "ro4350b") and bool(band)
    output = {"device": device, "status": "CANDIDATE", "notice": synthesis.NOTICE, "f0_ghz": f0_ghz,
              "reference_ohm": reference_ohm, "stack": stack, "grid_mm": .1,
              "native_template_matches_inputs": native, "port_roles": FAMILIES[device]["port_roles"],
              "units": "mm", "model": "Zero-thickness quasi-static microstrip. Dimensions follow trace centerlines."}
    def line(ohm):
        result = width_for_impedance(ohm, height_mm, er)
        result["width_mm"] = round(result["width_mm"], 1)
        result["quarter_wave_mm"] = 299.792458 / (4 * f0_ghz * math.sqrt(result["effective_er"]))
        return result
    if device == "branchline":
        output["arms"] = {"series": line(reference_ohm / math.sqrt(2)), "shunt": line(reference_ohm)}
        if native and allow_archive:
            selected = synthesis.candidate_from_run()
            output.update(geometry_ir=selected["geometry_ir"], dimensioning=selected["dimensioning"],
                          calibration_profile=selected["calibration"]["profile"], reference_artifacts=selected["reference_artifacts"])
    elif device == "wilkinson":
        calculated = wilkinson(f0_ghz * 1e9, height_mm, er, reference_ohm)
        output["branch"] = calculated["branch"]
        output["feed"] = calculated["feed"]
        output["quarter_wave_centerline_mm"] = calculated["branch_length_mm"]
        output["isolation_resistance_ohm"] = calculated["isolation_resistance_ohm"]
        if native:
            from .wilkinson import dimensioned_ir
            output["geometry_ir"] = dimensioned_ir()
    elif device == "wilkinson_1to4":
        output.update(equal_tree_sizing(4, f0_ghz, height_mm, er, reference_ohm))
        output["stack"].setdefault("material", "ro4350b" if height_mm == .762 and er == 3.66 else "unspecified")
        output["design_assumptions"] = {"power_split": "equal", "output_phase": "in_phase", "tree_stages": 2}
        if native:
            output["native_band_ghz"] = band
            output["geometry_ir"] = native_module(device).dimensioned_ir(center_frequency_ghz=f0_ghz)
            output["candidate_dimensions_mm"] = {
                name: value for name, value in output["geometry_ir"]["parameters"].items() if name.endswith("_mm")
            }
    elif device == "rat_race":
        ring = line(reference_ohm * math.sqrt(2))
        radius = 6 * ring["quarter_wave_mm"] / (2 * math.pi)
        snapped = round(radius, 1)
        if snapped <= ring["width_mm"] / 2:
            raise ValueError("Ring geometry collapses on this grid")
        output.update(ring=ring, feed=line(reference_ohm), continuous_centerline_radius_mm=radius,
                      centerline_radius_mm=snapped, placement_angles_deg={"P1": 0, "P2": 60, "P3": 120, "P4": 180},
                      arcs_in_order_deg=[60, 60, 60, 180])
        if native:
            output["geometry_ir"] = {"design_id": "RF_AGENT_RAT_RACE", "revision": 1, "units": "mm",
                                     "topology": "single_section_microstrip_rat_race", "parameters": {
                                         "radius_mm": snapped, "ring_width_mm": ring["width_mm"],
                                         "feed_width_mm": output["feed"]["width_mm"], "feed_length_mm": 5.0}}
    elif device == "single_stub":
        output.update(single_stub.dimensions(f0_ghz, reference_ohm, load_ohm, line(reference_ohm)))
    else:
        if load_ohm is None:
            raise ValueError("Quarter-wave transformer requires a real positive load_ohm")
        positive(load_ohm=load_ohm)
        section = line(math.sqrt(reference_ohm * load_ohm))
        length = round(section["quarter_wave_mm"], 1)
        if length <= 0:
            raise ValueError("Transformer geometry collapses on this grid")
        output.update(load_ohm=load_ohm, section=section, section_length_mm=length)
    return output


def native_module(device):
    if device == "single_stub":
        return single_stub
    if device == "wilkinson":
        from . import wilkinson
        return wilkinson
    if device == "wilkinson_1to4":
        from . import wilkinson_1to4
        return wilkinson_1to4
    if device == "rat_race":
        from . import rat_race
        return rat_race
    if device == "quarter_wave_transformer":
        from . import quarter_wave
        return quarter_wave
    raise ValueError(f"No separate native device adapter for {device}")


def inspect_device(device, run_id):
    result = native_module(device).inspect_run(run_id)
    if device in ("rat_race", "wilkinson_1to4", "quarter_wave_transformer"):
        result = dict(result, metrics=[{"metric": key, "status": "PASS" if row["passed"] else "FAIL", "role": "hard", **row}
                                      for key, row in result["metrics"].items()])
        result.setdefault("band_ghz", FAMILIES[device]["native_band_ghz"])
        result["artifacts"] = {k: {"path": result[k+"_path"], "sha256": result[k+"_sha256"]}
                               for k in ("model", "touchstone")}
    return result
