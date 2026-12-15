"""Package one electrically passing, independently verified, native-audited branchline design."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from shutil import copyfile, copytree
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from . import builder, feedback_loop, model_audit, synthesis, verify_hfss_report, web_data
from tools.hfss.hfss_common import long_path, sha256_file

DEFAULT_OUTPUT = builder.ARCHIVE / "validation" / "four_interfaces_20261119_143600"
METRICS = {
    "return_loss_db": "回波损耗",
    "coupling_error_db": "3 dB 耦合误差",
    "isolation_db": "隔离度（S41、S23 取较差者）",
    "amplitude_imbalance_db": "幅度不平衡",
    "phase_imbalance_deg": "正交相位误差",
}
DIMENSIONS = {
    "series_width_mm": "串联臂宽",
    "shunt_width_mm": "并联臂宽",
    "arm_length_mm": "支臂中心距",
    "feed_width_mm": "馈线宽度",
    "feed_length_mm": "馈线长度",
}


def require(test, message):
    if not test:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def checked_copy(src, destination, expected=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    copyfile(long_path(src), long_path(destination))
    if expected:
        require(sha256_file(destination) == expected, f"Copied artifact digest mismatch: {src.name}")


def inside_copy(src, destination):
    require(src.is_dir(), f"Missing native result tree: {src.name}")
    copytree(long_path(src), long_path(destination))


def verify_audit(src, archive, details, files):
    a = read(src)
    require(
        a["status"] == "PASS" and a["run_id"] == details["id"], "Model audit is not a PASS for this archive"
    )
    for name in ("model", "touchstone"):
        require(
            a["artifacts"][name]["sha256"] == details["artifacts"][name]["sha256"], "Audit evidence mismatch"
        )
    require(
        a["geometry_ir_sha256"] == sha256_file(archive / "geometry_ir.json"), "Audit IR fingerprint mismatch"
    )
    require(set(a["views"]) == {"top", "section", "iso"}, "Incomplete model audit views")
    data_file = src.parent / "native_geometry.json"
    require(a["native_geometry_sha256"] == sha256_file(data_file), "Native faces changed")
    native = read(data_file)
    require(native["run_id"] == details["id"], "Native geometry belongs to a different run")
    checks = model_audit.inspect_native(
        native, read(archive / "geometry_ir.json"), read(archive / "records/DesignSpec.json")
    )
    require(
        checks == a["checks"] and all(c["passed"] for c in checks), "Native geometry checks differ on replay"
    )
    files["audit/audit.json"] = (src, sha256_file(src))
    files["audit/native_geometry.json"] = (data_file, a["native_geometry_sha256"])
    for key, filename in (
        ("top", "hfss_top.png"),
        ("section", "hfss_port_section.png"),
        ("iso", "hfss_isometric.png"),
    ):
        path = src.parent / filename
        require(
            sha256_file(path) == a["view_sha256"][key] and path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n",
            "Audit view does not match",
        )
        files["audit/" + filename] = (path, a["view_sha256"][key])
    return a


def verify_native(src, details, files):
    r = read(src)
    require(r["ok"] is True and r["project_and_native_copy_verified"] is True, "Native comparison failed")
    require(
        r["project_sha256"] == details["artifacts"]["model"]["sha256"]
        and r["touchstone_sha256"] == details["artifacts"]["touchstone"]["sha256"],
        "Independent report fingerprint mismatch",
    )
    require(
        r["native_tree_files"] > 0 and r["design"] == "Branchline" and r["setup_sweep"] == "Setup1 : Sweep1",
        "Unexpected native result set",
    )
    channels = ["S11", "S21", "S31", "S41", "S23"]
    require(
        set(r["native_expressions"]) == {f"S(P{v[1]},P{v[2]})" for v in channels},
        "Independent check omitted an isolation or transfer channel",
    )
    path = src.parent / "paired_sweep.csv"
    require(sha256_file(path) == r["paired_sweep_sha256"], "Paired sweep changed")
    rows = np.genfromtxt(path, delimiter=",", names=True, encoding="utf-8")
    freq = rows["frequency_GHz"]
    require(
        r["paired_points"] == len(freq) == len(details["curves"]["frequencies_ghz"])
        and np.allclose(freq, details["curves"]["frequencies_ghz"], atol=1e-9, rtol=0),
        "Independent frequency grid differs",
    )
    for channel in channels:
        expr = f"S(P{channel[1]},P{channel[2]})"
        require(
            r["metrics"][expr]["max_abs_complex"] <= 1e-7
            and r["metrics"][expr]["max_abs_db"] <= 1e-6
            and np.all(np.abs(rows["HFSS_" + channel + "_dB"] - rows["S4P_" + channel + "_dB"]) <= 1e-6),
            "Independent native channel differs: " + channel,
        )
    require(
        r["frequency_max_abs_ghz"] <= 1e-9
        and r["metrics"]["arg(S21/S31)"]["max_abs_circular_error_deg"] <= 1e-5
        and np.all(
            np.abs((rows["HFSS_signed_phase_deg"] - rows["S4P_signed_phase_deg"] + 180) % 360 - 180) <= 1e-5
        ),
        "Frequency or signed phase differs",
    )
    vals = {
        "return_loss_db": -rows["HFSS_S11_dB"],
        "coupling_error_db": np.abs(rows["HFSS_S21_dB"] + 10 * math.log10(2)),
        "isolation_db": -np.maximum(rows["HFSS_S41_dB"], rows["HFSS_S23_dB"]),
        "amplitude_imbalance_db": np.abs(rows["HFSS_S21_dB"] - rows["HFSS_S31_dB"]),
        "phase_imbalance_deg": np.abs((rows["HFSS_signed_phase_deg"] + 180) % 360 - 180 - 90),
    }
    native_results = []
    for row in details["metrics"]:
        metric = row["metric"]
        v = vals[metric]
        require(np.all(np.isfinite(v)), f"Non-finite native metric: {metric}")
        worst = int(np.argmin(v) if row["operator"] == "gte" else np.argmax(v))
        threshold = row["threshold"]
        meets = v[worst] >= threshold if row["operator"] == "gte" else v[worst] <= threshold
        tolerance = 1e-5 if row["unit"] == "deg" else 2e-6
        index = int(np.argmin(abs(freq - row["worst_frequency_ghz"])))
        require(
            meets
            and abs(v[worst] - row["worst_value"]) <= tolerance
            and abs(v[index] - row["worst_value"]) <= tolerance
            and abs(freq[index] - row["worst_frequency_ghz"]) < 1e-9,
            f"Native metric differs from the passing full-band feedback: {metric}",
        )
        native_results.append(
            dict(
                metric=metric,
                worst_value=float(v[worst]),
                worst_frequency_ghz=float(freq[worst]),
                unit=row["unit"],
                operator=row["operator"],
                threshold=threshold,
                passed=True,
            )
        )
    files["independent/verification.json"] = (src, sha256_file(src))
    files["independent/paired_sweep.csv"] = (path, r["paired_sweep_sha256"])
    return r, native_results


def archive_for(run_id):
    require(builder.SAFE_NAME.fullmatch(run_id), "Invalid HFSS archive ID")
    return builder.ARCHIVE / run_id


def verify_repair(src, details, files):
    journal = read(src)
    observations = [journal["baseline"], *(e["result"] for e in journal["events"])]
    for obs in observations:
        require(Path(obs["run_dir"]).resolve() == archive_for(obs["run_id"]), "Unregistered trajectory path")
    result = feedback_loop.verify_trajectory(src)
    require(result["current_run"] == details["id"] and result["all_constraints_passed"], "Different final run")
    relevant = [e for e in journal["events"] if e["run_id"] == details["id"]
                and e["type"] == "repair" and e["comparison"]["decision"] == "accept"]
    require(len(relevant) == 1, "No unique accepted intervention for delivered model")
    event = relevant[0]
    before = next(o for o in observations if o["run_id"] == event["parent_run"])
    require(before["passed"] is False and event["result"]["passed"] is True, "Expected failed-to-passing repair")
    path = archive_for(before["run_id"])
    for name, sha in (("coupler.aedt", before["evidence"]["model_sha256"]),
                      ("coupler.s4p", before["evidence"]["touchstone_sha256"])):
        files["feedback/before/" + name] = (path / name, sha)
    for name in ("geometry_ir.json", "records/FeedbackReport.json"):
        files["feedback/before/" + name] = (path / name, sha256_file(path / name))
    files["feedback/trajectory.json"] = (src, sha256_file(src))
    return journal, before, event


def verify_sizing(src, details, ir, repair, files):
    record = read(src)
    seed = repair[0]["baseline"]["geometry_ir"] if repair else ir
    require(record["status"] == "CANDIDATE" and record["geometry_ir"] == seed, "Synthesis seed differs")
    if repair:
        require(record["synthesis_sha256"] == repair[0]["synthesis_sha256"], "Synthesis algorithm differs")
    reference = archive_for(record["reference_run_id"])
    for kind, name in (("model", "coupler.aedt"), ("touchstone", "coupler.s4p")):
        require(record["reference_artifacts"][kind]["sha256"] == sha256_file(reference / name),
                "Synthesis reference does not match HFSS archive")
    sheet = synthesis.dimensions_for_bridge(seed, builder.hf.SUBSTRATE, details["f0_ghz"],
                                           details["geometry"]["ports"][0]["reference_ohm"])
    require(record["dimensioning"] == sheet, "Sizing worksheet does not reproduce")
    files["sizing/synthesis.json"] = (src, sha256_file(src))
    calibration = record.get("calibration")
    if not calibration:
        return []
    require(calibration["reference_run_id"] == record["reference_run_id"] and
            calibration["candidates"][calibration["recommended_family"]]["geometry_ir"] == seed,
            "Calibration and archived seed differ")
    sources = calibration["sources"]
    ids = [row["run_id"] for row in sources]
    require(len(ids) == len(set(ids)) and record["reference_run_id"] in ids, "Invalid calibration source set")
    for row in sources:
        calibration_dir = archive_for(row["run_id"])
        require(row["geometry_ir"] == read(calibration_dir / "geometry_ir.json"), "Calibration IR changed")
        for name, sha in (("coupler.aedt", row["model_sha256"]), ("coupler.s4p", row["touchstone_sha256"]),
                          ("geometry_ir.json", row["geometry_sha256"])):
            path = calibration_dir / name
            require(sha256_file(path) == sha, "Calibration artifact changed")
            files[f"sizing/sources/{row['run_id']}/{name}"] = (path, sha)
    profile_path = Path(synthesis.__file__).with_name("branchline_sizing_profile.json")
    if profile_path.is_file():
        profile = read(profile_path)
        rows = [{k: r[k] for k in ("run_id", "model_sha256", "touchstone_sha256")} for r in sources]
        if profile["reference_run_id"] == record["reference_run_id"] and profile["sources"] == rows:
            files["sizing/branchline_sizing_profile.json"] = (profile_path, sha256_file(profile_path))
    return ids


def verify_skrf(src, details, files):
    record = read(src)
    check = record["metric_check"]
    require(record["status"] == "verified" and record["run_id"] == details["id"]
            and record["all_constraints_passed"] is True
            and record["samples"] == len(details["curves"]["frequencies_ghz"])
            and record["band_ghz"] == details["band_ghz"] and record["solver"] == details["solver"]
            and check["parser"] == "scikit-rf.Network" and check["independent_of_project_metric_implementation"]
            and record["mcp"]["outside_project"] and "rf_get_run" in record["mcp"]["tool_names"],
            "Independent scikit-rf/MCP acceptance is not bound to this solve")
    require(record["registered_feedback"]["sha256"] == details["artifacts"]["report"]["sha256"],
            "Different comparison feedback")
    for key in ("model", "touchstone"):
        a = record["artifacts"][key]
        require(a["matches_mcp_and_registered_simulation"] and a["sha256"] == details["artifacts"][key]["sha256"]
                and Path(a["path"]).resolve() == (builder.ROOT / details["artifacts"][key]["path"]).resolve(),
                "scikit-rf/MCP evidence fingerprint or path differs")
    measured = check["metrics"]
    require(set(measured) == set(METRICS) and set(measured["isolation_db"]["evaluated_paths"]) == {"S41", "S23"},
            "Independent check omitted constraints/channels")
    for row in details["metrics"]:
        actual = measured[row["metric"]]
        require(actual["operator"] == row["operator"] and actual["threshold"] == row["threshold"] and actual["passed"]
                and abs(actual["worst_value"] - row["worst_value"]) < 1e-8
                and abs(actual["worst_frequency_ghz"] - row["worst_frequency_ghz"]) < 1e-9,
                "scikit-rf full-band evaluation mismatch: " + row["metric"])
    files["independent/independent_skrf_mcp_acceptance.json"] = (src, sha256_file(src))
    return record


def report_text(details, audit, verified, ir, evidence, repair=None, sizing_ids=None, skrf=None, has_profile=False):
    band = details["band_ghz"]
    text = [
        f"# 四端口分支线电桥验收报告",
        "",
        f"运行编号 `{details['id']}`。五项指标在 {band[0]}–{band[1]} GHz 的 HFSS 插值扫频导出的 {verified['paired_points']} 个频点上全部通过。保存后的工程通过 {len(audit['checks'])} 项原生几何、端口、材料及设置审核。",
        "",
        "**电性能证据**　[HFSS 工程](hfss/coupler.aedt) · [同次导出的四端口 S 参数](hfss/coupler.s4p) · [原生解与 S4P 逐点比对](independent/paired_sweep.csv) · [数据对象](hfss/records/FeedbackReport.json)",
        "",
        "| 带内指标 | 设计约束 | 最差值 | 最差频点（GHz） | 判定 |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    for r in details["metrics"]:
        unit = "°" if r["unit"] == "deg" else " dB"
        op = "≥" if r["operator"] == "gte" else "≤"
        text += [
            f"| {METRICS[r['metric']]} | {op} {r['threshold']:g}{unit} | {r['worst_value']:.5f}{unit} | {r['worst_frequency_ghz']:.3f} | 通过 |"
        ]
    text += [
        "",
        "## 最终工程与建模审核",
        "",
        f"项目采用 {details['solver']}、PyAEDT {evidence['pyaedt_version']}。端口为 P1 输入、P2 直通、P3 耦合、P4 隔离，参考阻抗为 50 Ω。",
    ]
    dims = "、".join(f"{DIMENSIONS[k]} {ir['parameters'][k]:g} mm" for k in DIMENSIONS)
    text += [
        "",
        dims + "。可编辑几何见 [Geometry IR](hfss/geometry_ir.json)。",
        "",
        "审核图根据副本中重新读取的原生面、边和端口生成。详见[原生建模审核](audit/audit.json)。",
        "",
        "![保存后的电桥俯视图](audit/hfss_top.png)",
        "",
        "[等轴测视图](audit/hfss_isometric.png) · [P1 端面和积分线](audit/hfss_port_section.png)",
        "",
        "## 独立复核与文件使用",
        "",
        f"从原生结果目录独立提取 {verified['setup_sweep']} 中的五条复数 S 通道，逐点与导出的 Touchstone 比对，并用原生数据独立复算五项约束。[原生报表核验](independent/verification.json) · [五指标复算](independent/native_metrics.json)",
        "",
        "解压至简短的 ASCII 路径，保持 `hfss/coupler.aedt` 与同目录的 `coupler.aedtresults/` 成对，再使用 HFSS 2026.1 打开。所有归档原件保留采集时的路径字段，解压后的证据位置和 SHA-256 以[包内相对路径清单](manifest.json)为准。",
        "",
        "尺寸工作表仅解释综合起点与几何变量。电路级预测，未经 HFSS 验证。公式及假设见[尺寸工作表](dimensioning.json)。",
        "",
        f"本次验收范围为 {details['geometry']['substrate']['name']} 单节四端口微带电桥的 HFSS 全波仿真；板级实测、制造偏差与其他拓扑需另行验收。",
        "",
    ]
    if repair:
        _, before, event = repair
        proposal = event["proposal"]
        text += ["## 单变量修正与重新仿真", "",
                 f"初始工程 `{before['run_id']}` 全带验收未通过。将{DIMENSIONS[proposal['parameter']]}从 "
                 f"{proposal['old_mm']:g} mm 改为 {proposal['new_mm']:g} mm，其他四项几何尺寸保持相同。"
                 "修正版独立重建并重新求解。按预定规则复算后接受该版本。",
                 "", "[初始 AEDT](feedback/before/coupler.aedt) · [初始 S4P](feedback/before/coupler.s4p) · "
                 "[初始指标](feedback/before/records/FeedbackReport.json) · [修正后 AEDT](hfss/coupler.aedt) · "
                 "[修正后 S4P](hfss/coupler.s4p) · [完整轨迹](feedback/trajectory.json)", ""]
        for old in before["metrics"]:
            if not old["passed"]:
                new = next(r for r in details["metrics"] if r["metric"] == old["metric"])
                text += [f"{METRICS[old['metric']]}带内最差值从 {old['worst_value']:.5f} {old['unit']} "
                         f"变为 {new['worst_value']:.5f} {new['unit']}。", ""]
    if sizing_ids is not None:
        text += ["## 起始尺寸与开发标定资料", "",
                 "电路级预测，未经 HFSS 验证。原始综合工作表用于选择初始几何，记录有基板、臂阻抗、长度约定和网格。"
                 "[原始综合记录及尺寸工作表](sizing/synthesis.json) · [交付几何的尺寸工作表](dimensioning.json)", ""]
        if sizing_ids:
            text += [f"本次综合显式使用 {len(sizing_ids)} 个开发标定归档。每项均随包附带 Geometry IR、"
                     "原始 AEDT 和 S4P，可从文件清单复查指纹。", ""]
            text += [f"- `{name}` · [AEDT](sizing/sources/{name}/coupler.aedt) · "
                     f"[S4P](sizing/sources/{name}/coupler.s4p)" for name in sizing_ids]
            text += [""]
        if has_profile:
            text += ["默认标定配置的参考运行、输入顺序及指纹与本次显式输入一致。"
                     "[可复用的默认标定清单](sizing/branchline_sizing_profile.json)", ""]
    if skrf:
        text += [f"scikit-rf {skrf['metric_check']['scikit_rf']} 对全部输出频点独立复算。"
                 f"外部 MCP 客户端通过协议 {skrf['mcp']['protocol']} 读取了同一运行，核对了 AEDT 与 S4P 的 SHA-256。"
                 "[独立验收记录](independent/independent_skrf_mcp_acceptance.json)", ""]
    text += ["该结果对应已存档的几何、材料参数及 HFSS 收敛和插值设置。"
             "制造公差、器件批次和整板实测误差需要另外验证。", ""]
    return "\n".join(text)


def package(run_id, audit_path, report_path, output_root, *, trajectory=None, synthesis_path=None, skrf=None,
            feedback_figure=None):
    details = web_data.run_detail(run_id)
    require(
        details["passed"] is True
        and len(details["metrics"]) == 5
        and {r["metric"] for r in details["metrics"]} == set(METRICS)
        and all(r["passed"] for r in details["metrics"]),
        "Refusing release: not all five HFSS constraints pass",
    )
    archive = builder.ARCHIVE / run_id
    files = {}
    audit = verify_audit(Path(audit_path).resolve(strict=True), archive, details, files)
    native, metrics = verify_native(Path(report_path).resolve(strict=True), details, files)
    repair = verify_repair(Path(trajectory).resolve(strict=True), details, files) if trajectory else None
    sizing_ids = (verify_sizing(Path(synthesis_path).resolve(strict=True), details,
                                read(archive / "geometry_ir.json"), repair, files) if synthesis_path else None)
    external = verify_skrf(Path(skrf).resolve(strict=True), details, files) if skrf else None
    if feedback_figure:
        image = Path(feedback_figure).resolve(strict=True)
        require(repair and image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "Expected repair and PNG figure")
        files["feedback/fullwave_comparison.png"] = (image, sha256_file(image))
    pub = read(archive / "publication_manifest.json")
    for name, sha in pub["files"].items():
        require(Path(name).name == name, "Unexpected path in solver manifest")
        files["hfss/" + name] = (archive / name, sha)
    for name in ("DesignSpec", "GeometrySpec", "SimulationResult", "FeedbackReport"):
        path = archive / "records" / (name + ".json")
        files["hfss/records/" + path.name] = (path, sha256_file(path))
    files["hfss/records/FeedbackReport.json"] = (
        archive / "records/FeedbackReport.json",
        details["artifacts"]["report"]["sha256"],
    )
    for name in ("evidence.json", "publication_manifest.json"):
        files["hfss/" + name] = (archive / name, sha256_file(archive / name))
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    final = output_root / ("delivery_" + run_id)
    if final.exists():
        raise FileExistsError(f"Existing release directory: {final}")
    with tempfile.TemporaryDirectory(prefix=".rfpkg_", dir=output_root) as temporary:
        staging = Path(temporary) / "bundle"
        staging.mkdir()
        for name, (src, sha) in files.items():
            checked_copy(src, staging / name, sha)
        results = staging / "hfss/coupler.aedtresults"
        inside_copy(archive / "coupler.aedtresults", results)
        # Keep deep AEDT result trees readable on Windows.
        require(
            verify_hfss_report.tree_digest(Path(long_path(results)))
            == (native["native_tree_files"], native["native_tree_sha256"]),
            "Copied native result database differs from the independently verified source",
        )
        ir = read(staging / "hfss/geometry_ir.json")
        stack = details["geometry"]["substrate"]
        board = dict(
            name=stack["name"],
            height_mm=stack["thickness_mm"],
            permittivity=stack["relative_permittivity"],
            copper_thickness_mm=stack["copper_thickness_mm"],
            loss_tangent=stack["loss_tangent"],
        )
        worksheet = synthesis.dimensions_for_bridge(
            ir, board, details["f0_ghz"], details["geometry"]["ports"][0]["reference_ohm"]
        )
        write(staging / "dimensioning.json", worksheet)
        write(
            staging / "independent/native_metrics.json",
            {
                "model": "hfss/coupler.aedt",
                "touchstone": "hfss/coupler.s4p",
                "native_data": "independent/paired_sweep.csv",
                "metrics": metrics,
            },
        )
        summary = report_text(details, audit, native, ir, read(staging / "hfss/evidence.json"), repair, sizing_ids,
                              external, "sizing/branchline_sizing_profile.json" in files)
        if feedback_figure:
            summary += "\n## 修正前后全波频响\n\n![修正前后全波频响](feedback/fullwave_comparison.png)\n\n"
            summary += "[初始 AEDT](feedback/before/coupler.aedt) · [初始 S4P](feedback/before/coupler.s4p) · "
            summary += "[交付 AEDT](hfss/coupler.aedt) · [交付 S4P](hfss/coupler.s4p)\n"
        (staging / "验收报告.md").write_text(summary, encoding="utf8")
        root = Path(long_path(staging))
        entries = {
            p.relative_to(root).as_posix(): sha256_file(p) for p in sorted(root.rglob("*")) if p.is_file()
        }
        write(
            staging / "manifest.json",
            dict(
                version=1,
                run_id=run_id,
                model="hfss/coupler.aedt",
                touchstone="hfss/coupler.s4p",
                native_results="hfss/coupler.aedtresults",
                geometry_audit="audit/audit.json",
                independent="independent/verification.json",
                files=entries,
            ),
        )
        members = dict(entries, **{"manifest.json": sha256_file(staging / "manifest.json")})
        zpath = staging / f"RF-Bridge-{run_id}.zip"
        with ZipFile(zpath, "w", compression=ZIP_DEFLATED, compresslevel=4, allowZip64=True) as z:
            for filename in members:
                z.write(root / filename, arcname=filename)
        with ZipFile(zpath) as z:
            require(set(z.namelist()) == set(members), "ZIP member list differs")
            for name, sha in members.items():
                with z.open(name) as f:
                    require(hashlib.file_digest(f, "sha256").hexdigest() == sha, "ZIP digest mismatch: " + name)
        (staging / (zpath.name + ".sha256")).write_text(
            f"{sha256_file(zpath)}  {zpath.name}\n", encoding="ascii"
        )
        staging.rename(final)
    return final


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_id")
    p.add_argument("--audit", required=True, type=Path)
    p.add_argument("--native-report", required=True, type=Path)
    p.add_argument("--trajectory", type=Path)
    p.add_argument("--synthesis", type=Path)
    p.add_argument("--skrf", type=Path)
    p.add_argument("--feedback-figure", type=Path)
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    a = p.parse_args()
    print(package(a.run_id, a.audit, a.native_report, a.output_root,
                  trajectory=a.trajectory, synthesis_path=a.synthesis, skrf=a.skrf, feedback_figure=a.feedback_figure))
