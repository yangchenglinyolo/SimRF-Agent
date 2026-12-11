"""Register a solved design against the phase-0 schema and recalculate it on each read."""
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile

from tools.hfss.hfss_evidence import read_snp, require_hfss_variation, require_linear_grid, require_passive_reciprocal

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "runs/rf_agent"
sys.path.insert(0, str(ROOT / "phase0/scripts"))
from validate_phase0 import EvidenceError, check_schema, check_protocol, read, require, sha256, within
from compute_s4p_metrics import evaluate


def _canonical(directory):
    from .builder import PARAMETERS, validate_ir, _convergence
    evidence = read(directory / "evidence.json")
    native = read(directory / "run_summary.json")
    publication = read(directory / "publication_manifest.json")
    ir = read(directory / "geometry_ir.json")
    validate_ir(ir)
    run_id = directory.name
    require(evidence["run_id"] == run_id and evidence["status"] == "SOLVED"
            and native["solved"] is native["setup_solved_flag"] is native["sweep_solved"] is True
            and ir == native["design_payload"] == evidence["geometry_ir"], "SOLVE_INVALID", run_id)
    native_dir = directory / "coupler.aedtresults"
    require(publication["native_results_present"] is True and native_dir.is_dir()
            and any(p.stat().st_size for p in native_dir.rglob("*.asol"))
            and any(p.stat().st_size for p in native_dir.rglob("*.ngmesh")),
            "SOLVE_INVALID", "native HFSS results absent")
    required_files = {"geometry_ir.json","coupler.aedt","coupler.s4p","run_summary.json","preflight.json",
                      "convergence.prop","solver_log.txt","design_variables.json","metrics.json",
                      "mesh_stats.txt","solver_profile.prof","touchstone_sha256.txt","validation.log"}
    require(required_files <= publication["files"].keys(),"SOLVE_INVALID","incomplete HFSS publication manifest")
    for name, expected_hash in publication["files"].items():
        require(sha256(within(directory,name)) == expected_hash, "FILE_HASH_MISMATCH", name)
    require(evidence["geometry_ir_sha256"] == publication["files"]["geometry_ir.json"],
            "MODEL_VERSION_MISMATCH","geometry IR hash differs from the solved revision")
    model, data = directory / "coupler.aedt", directory / "coupler.s4p"
    model_hash, data_hash = sha256(model), sha256(data)
    require(model_hash == native["project_sha256"] == evidence["model_sha256"] and
            data_hash == native["touchstone_sha256"] == evidence["touchstone_sha256"],
            "SOLVE_EVIDENCE_MISMATCH", "model or export differs")
    preflight = read(directory / "preflight.json")
    try:
        mesh = _convergence(directory / "convergence.prop")
    except (ValueError,RuntimeError) as exc:
        raise EvidenceError("SOLVE_INVALID",str(exc)) from exc
    require(preflight == evidence["preflight"] and preflight["aedt_validation"] is True
            and evidence["convergence"] == mesh,
            "SOLVE_INVALID", "geometry or mesh verification differs")
    dims = {native_name: ir["parameters"][name] for name,(native_name,_) in PARAMETERS.items()}
    dims.update(z_SUB_h_Core=preflight["material"]["height_mm"],z_BLC_h_Copper=preflight["copper_thickness_mm"])
    for path in (directory / "convergence.prop", data):
        try:
            require_hfss_variation(path, dims)
        except ValueError as exc:
            raise EvidenceError("MODEL_VERSION_MISMATCH", str(exc)) from exc
    log = (directory/"solver_log.txt").read_text(errors="replace")
    require("Normal completion of simulation" in log and "frequency sweep complete. Converged" in log,
            "SOLVE_INVALID", "native HFSS sweep completion missing")
    protocol = read(ROOT / "phase0/evaluation_protocol.json")
    seed = ROOT / "phase0/records/COUPLER_3P5_BRANCHLINE"
    design = read(seed / "DesignSpec.json")
    mat = preflight["material"]
    stack = dict(name=mat["name"], relative_permittivity=mat["permittivity"], loss_tangent=mat["loss_tangent"],
                 thickness_mm=mat["height_mm"], copper_thickness_mm=mat["copper_thickness_mm"])
    require(stack == design["substrate"], "MODEL_VERSION_MISMATCH", "unexpected fabrication stack")
    for port in design["ports"]:
        observed = preflight["ports"][port["name"]]
        require(observed["role"] == port["role"] and observed["reference_ohm"] == port["reference_ohm"]
                and min(observed["signal_overlap_mm2"], observed["ground_overlap_mm2"]) > 0,
                "PORT_MAPPING_MISMATCH", port["name"])
    exported_text=data.read_text("utf-8-sig")
    port_headers = re.findall(r"^!\s*Port\[(\d+)\]\s*=\s*(\S+)\s*$", exported_text, re.M)
    require(port_headers == [(str(i), f"P{i}") for i in range(1,5)], "PORT_MAPPING_MISMATCH", "S4P order")
    band = tuple(protocol["frequency"]["target_band"])
    try:
        frequencies, matrices, _ = read_snp(data, 4)
        require_linear_grid(frequencies, *band, 161)
    except (ValueError, OverflowError) as exc:
        raise EvidenceError("SWEEP_MISMATCH", str(exc)) from exc
    try:
        require_passive_reciprocal(matrices)
    except ValueError as exc:
        raise EvidenceError("SOLVE_EVIDENCE_MISMATCH", str(exc)) from exc
    values = evaluate(data, band)
    recorded_metrics=read(directory/"metrics.json")
    require(all(json.dumps(values[k],sort_keys=True)==json.dumps(recorded_metrics[k],sort_keys=True)
                for k in ("pvs","metrics","frequency_range_ghz","frequency_points","all_constraints_passed")),
            "FEEDBACK_MISMATCH","stored metrics differ from the published S4P")
    require(values["format"]==protocol["s_parameters"]["format"],"SWEEP_MISMATCH","unexpected export representation")
    sweep = preflight["sweep"]
    require(sweep["points"] == values["frequency_points"] and [sweep["start_ghz"],sweep["stop_ghz"]]
            == values["frequency_range_ghz"], "SWEEP_MISMATCH", run_id)
    def provenance(file):
        return dict(source_kind="fullwave_simulation", project_path=model.relative_to(ROOT).as_posix(),
                    data_path=file.relative_to(ROOT).as_posix(), project_sha256=model_hash,
                    data_sha256=sha256(file), created_at=evidence["completed_utc"], source_ref="HFSS archive " + run_id)
    geometry_id = ir["design_id"] + "__geo__" + sha256(directory / "geometry_ir.json")[:16]
    design.update(id=ir["design_id"], design_id=ir["design_id"], geometry_id=geometry_id,
                  notes="受控分支线电桥，五个可编辑几何尺寸均位于 0.1 mm 栅格。",
                  provenance=provenance(directory / "geometry_ir.json"))
    design["units"]["s_parameter_format"] = values["format"]
    check_protocol(design, protocol)
    geom = dict(schema_version=design["schema_version"], id=geometry_id, design_id=ir["design_id"],
                revision=ir["revision"], topology=ir["topology"], data_origin="fullwave_simulation",
                parametric_template="rf_agent/builder.py", geometry_status="validated", grid_mm=0.1,
                grid_compliance="compliant", ports=design["ports"], provenance=design["provenance"],
                parameters={k: dict(value=v,unit="mm",source="geometry_ir.json") for k,v in ir["parameters"].items()})
    elements = {"series_arm":["arm_length_mm","series_width_mm"],"shunt_arm":["arm_length_mm","shunt_width_mm"],
                "port_feeds":["feed_length_mm","feed_width_mm"]}
    geom["elements"] = [dict(element_id=name,kind="microstrip",net="RF_PATH",parameters=dims) for name,dims in elements.items()]
    geom["connections"] = [{"from":"series_arm","to":"shunt_arm"},{"from":"port_feeds","to":"series_arm"}]
    source = provenance(data)
    result = dict(schema_version=design["schema_version"], id="rf:"+run_id, data_origin="fullwave_simulation",
                  design_id=design["id"], geometry_id=geometry_id,run_id=run_id, solver="HFSS",
                  solver_version=evidence["solver"], status="completed", mesh_convergence="passed",
                  model_artifact=dict(path=source["project_path"],sha256=model_hash,format="aedt"),
                  touchstone=dict(path=source["data_path"],sha256=data_hash,format="s4p",ports=4,reference_impedance_ohm=50),
                  ports=design["ports"], frequency_points=values["frequency_points"],
                  frequency_range_ghz=values["frequency_range_ghz"], setup=json.dumps(preflight["adaptive"]),
                  sweep=json.dumps(sweep), provenance=source, execution=dict(solver_status="CONVERGED",
                  data_validity="VALID",port_order=[1,2,3,4], pyaedt_version=evidence["pyaedt_version"],
                  builder_sha256=evidence["builder_sha256"], convergence=evidence["convergence"]))
    feedback = dict(schema_version=design["schema_version"], id=result["id"]+"__computed_feedback",
                    design_id=design["id"], geometry_id=geometry_id, result_id=result["id"], data_origin="fullwave_simulation",
                    verified_by="computed_from_touchstone", metric_protocol=protocol["protocol_id"], metrics=values["metrics"],
                    pvs=values["pvs"], all_constraints_passed=values["all_constraints_passed"], diagnoses=[],
                    proposed_actions=[],provenance=source)
    records = dict(DesignSpec=design, GeometrySpec=geom, SimulationResult=result, FeedbackReport=feedback)
    for name,obj in records.items():
        check_schema(name,obj)
    return records


def _directory(run_id):
    require(isinstance(run_id, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,47}", run_id),
            "INVALID_INPUT", "invalid local HFSS run ID")
    directory = within(ARCHIVE,run_id)
    require((directory / "evidence.json").is_file(), "UNKNOWN_SIMULATION_ID", run_id)
    return directory


def _check_stored(directory, records):
    for name,obj in records.items():
        stored = read(directory / "records" / (name+".json"))
        check_schema(name,stored)
        require(json.dumps(stored,sort_keys=True) == json.dumps(obj,sort_keys=True), "RECORD_MISMATCH", name)


def register_run(run_dir):
    directory = Path(run_dir).resolve(strict=True)
    require(directory == _directory(directory.name), "INVALID_PATH", "expected registered archive root")
    records = _canonical(directory)
    final = directory / "records"
    if not final.exists():
        stage = Path(tempfile.mkdtemp(dir=directory,prefix=".records-"))
        try:
            for name,obj in records.items():
                (stage / (name+".json")).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+"\n","utf-8")
            try:
                stage.rename(final)
            except FileExistsError:
                if not final.is_dir():
                    raise
        finally:
            if stage.exists():
                shutil.rmtree(stage)
    _check_stored(directory,records)
    return records


def read_feedback(simulation_id, design_id):
    directory = _directory(simulation_id.removeprefix("rf:"))
    require((directory/"records").is_dir(), "UNKNOWN_SIMULATION_ID", "HFSS run has not been registered")
    records = _canonical(directory)
    _check_stored(directory, records)
    require(records["DesignSpec"]["id"] == design_id, "DESIGN_ID_MISMATCH", design_id)
    return records["FeedbackReport"]
