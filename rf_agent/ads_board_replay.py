"""Replay an HFSS board S6P and two native ADS fixed-code datasets without invoking a solver."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def check_native(bank, datasets):
    """Run in the Keysight Python that supplies the native ADS dataset reader."""
    from keysight.ads import dataset

    with np.load(bank, allow_pickle=False) as data:
        frequency_hz = data["frequency_ghz"] * 1e9
        matrices = data["matrices"]
    if (frequency_hz.ndim != 1 or frequency_hz.size < 2 or not np.isfinite(frequency_hz).all()
            or not np.all(np.diff(frequency_hz)>0)):
        raise ValueError("Invalid native ADS frequency axis")
    nf = frequency_hz.size
    if matrices.shape != (2, 128, nf, 2, 2) or len(datasets) != 2:
        raise ValueError("Invalid two-port fixed-command bank")
    for tier, source in enumerate(datasets):
        with dataset.open(str(source)) as ds:
            frame = ds["SweepState.SP1.SP"].to_dataframe().reset_index().sort_values(["Code", "freq"])
            if len(frame) != 128 * nf or not frame.set_index(["Code", "freq"]).index.is_unique:
                raise ValueError("Missing or duplicate native ADS row")
            np.testing.assert_array_equal(frame["Code"], np.repeat(np.arange(128), nf))
            np.testing.assert_allclose(frame["freq"], np.tile(frequency_hz, 128), rtol=0, atol=0.05)
            for out in range(2):
                for inp in range(2):
                    actual = frame[f"S[{out+1},{inp+1}]"].to_numpy().reshape(128, nf)
                    np.testing.assert_array_equal(actual, matrices[tier, :, :, out, inp])
    sample_count = 2 * 128 * nf
    return dict(datasets=2, full_matrices=sample_count, complex_s21_samples=sample_count, maximum_complex_difference=0.0)


def read_native(bank, datasets):
    """Read binary DS on this host; the executable is selected by the host, never by the card."""
    try:
        from keysight.ads import dataset
    except ImportError:
        configured = os.environ.get("HPEESOF_DIR")
        simulator = shutil.which("hpeesofsim")
        root = (Path(configured) if configured else Path(simulator).resolve().parents[1]
                if simulator else Path("D:/Program Files/Keysight/ADS2026"))
        python = root / "tools/python" / ("python.exe" if os.name == "nt" else "bin/python3")
        if not python.is_file():
            raise ValueError("Set HPEESOF_DIR to the installed ADS release for native dataset readback")
        env = dict(os.environ, HPEESOF_DIR=str(root), PATH=str(root / "bin") + os.pathsep + os.environ["PATH"])
        cmd = [str(python), "-I", "-B", str(Path(__file__).resolve()), str(bank), *map(str, datasets)]
        result = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if result.returncode:
            raise ValueError("ADS dataset readback failed: " + result.stderr.strip()[-200:])
        return json.loads(result.stdout)
    return check_native(bank, datasets)


def replay(card):
    from hub.rag.corpus import NOTICE, digest, path_for
    from .fixed_table_coverage_band import SWEEP_MHZ, assess_frequency, reference_paths
    from .fixed_table_verdict import evaluate_verdict

    spec = card["details"]["ads_fixed_board_replay"]
    paths = {key: path_for(spec[key]) for key in (
        "manifest", "coverage", "bank", "board", "s6p", "closure", "snapshot", "last_model", "last_export")}
    archive = json.loads(paths["manifest"].read_bytes())
    saved = json.loads(paths["coverage"].read_bytes())
    closure = json.loads(paths["closure"].read_bytes())
    freq = list(SWEEP_MHZ)
    if (archive["notice"] != NOTICE or saved["notice"] != NOTICE or archive["frequency_mhz"] != freq
            or archive["actual_solver_runs"] != 2 or not archive["fresh_output_directory"]
            or archive["outside_ports"] != {"P1": "AEXT", "P2": "BEXT", "reference_ohm": 50}
            or archive["six_port"]["connection"] != ["AEXT", "BEXT", "ALoad0", "ALoad1", "BLoad0", "BLoad1"]):
        raise ValueError("Unexpected port, frequency or command provenance")
    source = saved["sources"]
    for key, source_key in (("board", "hfss_project"), ("s6p", "hfss_board_s6p"), ("bank", "bank"),
                            ("manifest", "ads_manifest")):
        if digest(paths[key]) != source[source_key]["sha256"]:
            raise ValueError("ADS readback refers to a different " + key)
    six = archive["six_port"]
    if (archive["input_sha256"][six["project"]] != digest(paths["board"])
            or archive["input_sha256"][six["touchstone"]] != digest(paths["s6p"])
            or archive["replay_npz_sha256"] != closure["table_sha256"] or digest(paths["bank"]) != closure["table_sha256"]):
        raise ValueError("Board extraction or frozen table fingerprint differs")
    datasets = []
    if len(archive["tiers"]) != 2 or len(spec["tiers"]) != 2:
        raise ValueError("Expected two bias tiers")
    for i, row in enumerate(archive["tiers"]):
        entry = spec["tiers"][i]
        ds, net = path_for(entry["dataset"]), path_for(entry["netlist"])
        line = 'S6P:PrintedBoard  ' + ' '.join(six["connection"]) + ' 0 File="' + six["touchstone"] + '"'
        meta = source["datasets"][i]
        if (row["tier"] != i or meta["tier"] != i or row["dataset_block"] != "SweepState.SP1.SP"
                or digest(ds) != row["dataset_sha256"] or digest(net) != row["netlist_sha256"]
                or meta["dataset"]["sha256"] != row["dataset_sha256"] or meta["netlist"]["sha256"] != row["netlist_sha256"]
                or digest(path_for(entry["log"])) != row["log_sha256"]
                or line not in net.read_text(encoding="utf-8")):
            raise ValueError("Native ADS source differs for tier " + str(i))
        datasets.append(ds)
    native = read_native(paths["bank"], datasets)
    with np.load(paths["bank"], allow_pickle=False) as bank:
        np.testing.assert_allclose(bank["frequency_ghz"] * 1000, freq, rtol=0, atol=1e-6)
        z = bank["matrices"][..., 1, 0]
    samples = {("C", tier, code, f): z[tier, code, i] for tier in range(2)
               for code in range(128) for i, f in enumerate(freq)}
    refs = reference_paths(samples, freq, "native_ads_readback")
    if [r["mhz"] for r in saved["rows"]] != freq:
        raise ValueError("Coverage source frequency grid differs")
    spans = []
    for i, row in enumerate(saved["rows"]):
        tiers, common = assess_frequency([dict(enumerate(z[t, :, i])) for t in range(2)], refs["C", row["mhz"]])
        if not common["exact"] or common["interval_deg"] is None:
            raise ValueError("Missing shared phase reference in ADS data")
        widths = [t["measured_span_lower_bound_deg"] for t in tiers] + [common["span_deg"]]
        expected = [row[name + "_span_deg"] for name in ("low", "high", "common")]
        np.testing.assert_allclose(widths, expected, atol=1e-9, rtol=0)
        np.testing.assert_allclose(common["interval_deg"], [row["common_min_deg"], row["common_max_deg"]], atol=1e-9, rtol=0)
        spans.append(widths)
    summary = {}
    for i, name in enumerate(("low", "high", "common")):
        values = np.asarray(spans)[:, i]
        summary[name] = dict(min_span_deg=float(values.min()), min_at_mhz=freq[int(values.argmin())],
                             count_at_or_above_380=int(np.count_nonzero(values >= 380)))
        reference = saved["summary"][name]
        if (not np.isclose(reference["min_span_deg"], summary[name]["min_span_deg"], atol=1e-9, rtol=0)
                or any(reference[k] != summary[name][k] for k in ("min_at_mhz", "count_at_or_above_380"))):
            raise ValueError("Saved ADS summary differs")
    last, = closure["archived_native_sources"]
    if (closure["state"] != "closed_by_workflow_change" or closure["queue_exited"] is not True
            or closure["supervisor_exited"] is not True or digest(paths["snapshot"]) != closure["native_snapshot_sha256"]
            or digest(paths["last_model"]) != last["model_sha256"] or digest(paths["last_export"]) != last["export_sha256"]):
        raise ValueError("Incomplete HFSS dispatch closure")
    snap = json.loads(paths["snapshot"].read_bytes())
    if snap["table_sha256"] != closure["table_sha256"]:
        raise ValueError("Native snapshot belongs to a different fixed table")
    native_status = {k: v["status"] for k, v in evaluate_verdict(snap)["metrics"].items()}
    if native_status != closure["native_380_verdict"]:
        raise ValueError("Native HFSS outcome differs from the closure record")
    observed = dict(notice=NOTICE, freeze_mhz=3500, frequency_mhz=freq,
                    circuit_prediction=dict(notice=NOTICE, summary=summary, span_columns=["low", "high", "common"],
                                            span_by_frequency_deg=spans, phase_reference=saved["phase_reference"]),
                    native_dataset_readback=native, board=dict(project=spec["board"], s6p=spec["s6p"]),
                    per_code_hfss=dict(state=closure["state"], verdict_at_closure=native_status, closure=spec["closure"],
                                       last_model=spec["last_model"], last_export=spec["last_export"]))
    return dict(case_id=card["id"], observed=observed, evidence=card["details"]["files"])


if __name__ == "__main__":
    try:
        print(json.dumps(check_native(sys.argv[1], sys.argv[2:])))
    except AssertionError as exc:
        sys.exit(str(exc))
