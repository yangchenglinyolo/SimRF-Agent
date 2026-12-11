"""Read an isolated copy of an existing HFSS solution and cross-check its exported sweep."""
import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from datetime import datetime, timezone

import numpy as np
from tools.hfss.hfss_common import long_path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree_digest(directory):
    directory = Path(long_path(directory))
    index = {p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob("*")) if p.is_file()}
    return len(index), hashlib.sha256(json.dumps(index, sort_keys=True).encode()).hexdigest()


@contextmanager
def reopen_solved_copy(model, design_name, work_root, *, model_sha256):
    """Open a verified AEDT project and results copy in a separate desktop."""
    from ansys.aedt.core import Hfss
    from tools.hfss.hfss_common import AEDT_VERSION

    model = Path(model)
    results = model.with_suffix(".aedtresults")
    count, fingerprint = tree_digest(results)
    if not count or digest(Path(long_path(model))) != model_sha256:
        raise ValueError("Missing native results or different source project")
    work_root = Path(work_root).resolve()
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="reopen_", dir=work_root, ignore_cleanup_errors=True) as directory:
        copy = Path(directory) / model.name
        if not str(copy).isascii() or len(str(copy)) > 90:
            raise ValueError("Native verification needs a short ASCII working path")
        shutil.copyfile(long_path(model), copy)
        shutil.copytree(long_path(results), copy.with_suffix(".aedtresults"))
        if digest(copy) != model_sha256 or tree_digest(copy.with_suffix(".aedtresults")) != (count, fingerprint):
            raise ValueError("The isolated native copy differs from the solved source")
        app = Hfss(project=str(copy), version=AEDT_VERSION, non_graphical=True,
                   new_desktop=True, close_on_exit=True)
        try:
            if Path(app.project_file).resolve() != copy.resolve() or app.design_name != design_name:
                raise ValueError("AEDT opened an unexpected project or design")
            yield app
        finally:
            app.release_desktop(close_projects=True, close_desktop=True)


def exported_sweep(path):
    # Read this archived four-port GHz/MA export independently of the project evaluator.
    lines = [row.split("!", 1)[0].strip() for row in path.read_text("utf-8-sig").splitlines()]
    options = [r for r in lines if r.startswith("#")]
    if len(options) != 1 or options[0].upper().split()[:5] != ["#", "GHZ", "S", "MA", "R"] or float(options[0].split()[5]) != 50:
        raise ValueError("Expected the registered 50 ohm GHz/MA four-port export")
    numbers = np.asarray([float(v) for r in lines if r and not r.startswith("#") for v in r.split()]).reshape((-1, 33))
    pairs = numbers[:, 1:].reshape((-1,4,4,2))
    return numbers[:,0], pairs[...,0] * np.exp(1j * np.radians(pairs[...,1]))


def wrap(degrees):
    return (degrees + 180) % 360 - 180


def crosscheck(archive, destination, scratch):
    from ansys.aedt.core import Hfss, __version__ as pyaedt_version
    archive = Path(archive).resolve(strict=True)
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=False)
    src = archive/"coupler.aedt"
    ts = archive/"coupler.s4p"
    results = archive/"coupler.aedtresults"
    manifest = json.loads((archive/"publication_manifest.json").read_text("utf8"))
    if digest(src) != manifest["files"][src.name] or digest(ts) != manifest["files"][ts.name]:
        raise ValueError("Archive differs from published model or S4P")
    expected_tree = tree_digest(results)
    setup = "Setup1 : Sweep1"
    tol = {"frequency_ghz":1e-9, "magnitude_db":1e-6, "complex_abs":1e-7, "phase_deg":1e-5}
    freq, exported = exported_sweep(ts)
    with tempfile.TemporaryDirectory(prefix="rep_", dir=scratch) as directory:
        work = Path(directory).resolve()
        if not str(work).isascii() or len(str(work)) > 90:
            raise ValueError("HFSS copy requires a short ASCII workspace")
        copy = work/src.name
        shutil.copyfile(src,copy)
        shutil.copytree(long_path(results),long_path(work/results.name))
        if tree_digest(work/results.name) != expected_tree or digest(copy) != digest(src):
            raise ValueError("Native copy differs from source")
        app = Hfss(project=str(copy), design="Branchline", version="2026.1", non_graphical=True,
                   new_desktop=True, close_on_exit=True)
        try:
            if Path(app.project_file).resolve() != copy or app.design_name != "Branchline":
                raise ValueError("AEDT opened a different design or project")
            if setup not in app.existing_analysis_sweeps:
                raise ValueError(f"Solved sweep not found: {app.existing_analysis_sweeps}")
            expressions = [f"S(P{i},P1)" for i in range(1,5)] + ["S(P2,P3)"]
            solution = app.post.get_solution_data(expressions=expressions, setup_sweep_name=setup,
                                                  primary_sweep_variable="Freq")
            if not solution or set(solution.expressions) != set(expressions):
                raise ValueError(f"Requested modal expressions unavailable: {getattr(solution,'expressions',None)}")
            scale = {"Hz":1e-9,"kHz":1e-6,"MHz":1e-3,"GHz":1.0}[solution.units_sweeps["Freq"]]
            database = []
            for expression in expressions:
                x, real = solution.get_expression_data(expression, "real")
                xi, imag = solution.get_expression_data(expression, "imag")
                if not np.array_equal(x,xi) or len(x) != len(freq) or not np.allclose(x*scale, freq, rtol=0, atol=tol["frequency_ghz"]):
                    raise ValueError("HFSS and Touchstone do not contain the same sweep grid")
                database.append(np.asarray(real)+1j*np.asarray(imag))
            report = np.column_stack(database)
            xf = np.asarray(x)*scale
            unit = solution.units_sweeps["Freq"]
        finally:
            app.release_desktop(close_projects=True, close_desktop=True)
    if tree_digest(results) != expected_tree or digest(src) != manifest["files"][src.name] or digest(ts) != manifest["files"][ts.name]:
        raise ValueError("Source evidence changed during comparison")
    if freq.size != 161 or not np.all(np.diff(freq)>0) or not np.allclose(freq[[0,-1]], [3.1,3.9], atol=1e-9,rtol=0):
        raise ValueError("Incomplete or unordered target band")
    s = np.column_stack((exported[:,:,0], exported[:,1,2]))
    emit = {"ok": True, "method": "PyAEDT Hfss.post.get_solution_data from existing native .aedtresults",
            "project":str(src), "project_sha256":digest(src),"touchstone":str(ts),"touchstone_sha256":digest(ts),
            "results":str(results),"native_tree_files":expected_tree[0],"native_tree_sha256":expected_tree[1],
            "isolated_copy":str(work),"project_and_native_copy_verified":True,"re_solved":False,
            "pyaedt_version":pyaedt_version,"solver_version":"HFSS 2026.1","design":"Branchline","setup_sweep":setup,
            "native_expressions":expressions,"native_frequency_unit":unit,"band_ghz":[float(freq[0]),float(freq[-1])],
            "paired_points":len(freq),"frequency_max_abs_ghz":float(np.max(abs(xf-freq))),
            "thresholds":tol,"metrics":{},"verified_utc":datetime.now(timezone.utc).isoformat()}
    ref_db=20*np.log10(abs(s))
    rep_db=20*np.log10(abs(report))
    ref_phase=np.angle(s[:,1]/s[:,2],deg=True)
    rep_phase=np.angle(report[:,1]/report[:,2],deg=True)
    for i, expression in enumerate(expressions):
        complex_error = abs(report[:,i]-s[:,i])
        db_error = abs(rep_db[:,i]-ref_db[:,i])
        emit["metrics"][expression] = {
            "max_abs_complex":float(np.max(complex_error)), "max_abs_db":float(np.max(db_error)),
            "worst_abs_db_at_ghz":float(freq[np.argmax(db_error)])}
        emit["ok"] &= bool(np.all(complex_error<=tol["complex_abs"]) and np.all(db_error<=tol["magnitude_db"]))
    phase_err=abs(wrap(rep_phase-ref_phase))
    emit["metrics"]["arg(S21/S31)"] = {"max_abs_circular_error_deg":float(np.max(phase_err)),
                                       "worst_at_ghz":float(freq[np.argmax(phase_err)])}
    emit["ok"] &= bool(np.all(phase_err<=tol["phase_deg"]))
    sweep=destination/"paired_sweep.csv"
    columns = ["frequency_GHz"]
    series = [freq]
    for i, channel in enumerate(["S11","S21","S31","S41","S23"]):
        columns.extend([f"HFSS_{channel}_dB",f"S4P_{channel}_dB"])
        series.extend([rep_db[:,i],ref_db[:,i]])
    columns.extend(["HFSS_signed_phase_deg","S4P_signed_phase_deg","circular_error_deg"])
    series.extend([rep_phase,ref_phase,phase_err])
    np.savetxt(sweep,np.column_stack(series),delimiter=",",header=",".join(columns),comments="",fmt="%.16g")
    emit["paired_sweep"] = str(sweep)
    emit["paired_sweep_sha256"] = digest(sweep)
    (destination/"verification.json").write_text(json.dumps(emit,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf8")
    if not emit["ok"]:
        raise ValueError("HFSS report and export differ beyond recorded tolerances")
    return emit


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--archive", required=True)
    args.add_argument("--output", required=True)
    args.add_argument("--scratch", default="C:/hfss_work/rfa")
    a=args.parse_args()
    result=crosscheck(a.archive, a.output, a.scratch)
    print(f"PASS {result['paired_points']} points for five S parameters and signed quadrature")
