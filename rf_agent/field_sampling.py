"""Export sampled complex field vectors from an already solved HFSS design.

The caller passes an open PyAEDT 1.9 ``Hfss`` app whose design is already
solved. This module never launches AEDT, never solves and never edits
sources/excitations. For each sample point it exports the real and imaginary
part of the x/y/z components of E, H or Jsurf through the fields calculator,
then records the magnitude of the full complex vector
``sqrt(sum(|Fi|^2))`` and the phase of the named projection component.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Sequence

QUANTITIES = {"E": "E", "H": "H", "Jsurf": "Jsurf"}
COMPONENTS = ("x", "y", "z")
_SCALAR_OPS = {"x": "ScalarX", "y": "ScalarY", "z": "ScalarZ"}
_TOUCHSTONE_RE = re.compile(r"^[^\\/]+\.s[1-9][0-9]?p$", re.IGNORECASE)
_FLOAT_RE = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
_DATA_LINE_RE = re.compile(rf"^\s*{_FLOAT_RE}(?:\s+{_FLOAT_RE}){{3}}\s*$")
OUTPUT_NAME = "field_samples.json"
# Short ASCII root for files AEDT reads/writes; override with RF_FIELD_TMP.
DEFAULT_TEMP_ROOT = r"C:\hfss_work\fs_tmp"
MAX_TEMP_PATH = 200
POINT_TOL_MM = 1e-4
# Component phase is undefined (null) when |F_c| <= this fraction of |F|.
PHASE_NULL_REL = 1e-9


class FieldSamplingError(ValueError):
    """Raised for invalid inputs or ambiguous/unexpected export data."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _req_str(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise FieldSamplingError(f"{name} must be a non-empty string without surrounding spaces")
    return value


def _plain_file(archive: Path, name: str, value: Any) -> Path:
    value = _req_str(name, value)
    if value in (".", "..") or "/" in value or "\\" in value or ":" in value or Path(value).name != value:
        raise FieldSamplingError(f"{name} must be a plain filename inside archive_dir: {value!r}")
    path = archive / value
    if not path.is_file():
        raise FieldSamplingError(f"{name} not found in archive_dir: {value!r}")
    return path


def _finite(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FieldSamplingError(f"{name} must be a real number")
    v = float(value)
    if not math.isfinite(v):
        raise FieldSamplingError(f"{name} must be finite")
    return v


def _validate_points(points_mm: Any) -> list[list[float]]:
    if isinstance(points_mm, (str, bytes)) or not isinstance(points_mm, Sequence) or not points_mm:
        raise FieldSamplingError("points_mm must be a non-empty list of [x, y, z]")
    out: list[list[float]] = []
    for i, p in enumerate(points_mm):
        if isinstance(p, (str, bytes)) or not isinstance(p, Sequence) or len(p) != 3:
            raise FieldSamplingError(f"points_mm[{i}] must be [x, y, z]")
        out.append([_finite(f"points_mm[{i}]", c) for c in p])
    if len({tuple(p) for p in out}) != len(out):
        raise FieldSamplingError("points_mm contains duplicate points")
    return out


def _temp_root() -> Path:
    root = Path(os.environ.get("RF_FIELD_TMP", DEFAULT_TEMP_ROOT))
    s = str(root)
    if not s.isascii() or len(s) > MAX_TEMP_PATH - 60:
        raise FieldSamplingError(f"temp root must be short ASCII: {s!r}")
    root.mkdir(parents=True, exist_ok=True)
    return root


def parse_fld(path: Path, expected_points_mm: list[list[float]]) -> list[float]:
    """Parse an AEDT point export (x y z value, SI metres) strictly.

    Leading non-numeric header lines are allowed; after the first data line
    every non-blank line must have exactly four whitespace-separated floats.
    Points must match the request in order within ``POINT_TOL_MM``.
    """
    lines = Path(path).read_text(encoding="ascii", errors="strict").splitlines()
    values: list[float] = []
    rows: list[list[float]] = []
    in_data = False
    for ln, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if _DATA_LINE_RE.match(line):
            in_data = True
            rows.append([float(t) for t in line.split()])
        elif in_data:
            raise FieldSamplingError(f"{path.name}:{ln}: unexpected non-data line")
        elif any(ch.isdigit() for ch in line) and ("," in line or ";" in line or "\t" in line.strip()):
            raise FieldSamplingError(f"{path.name}:{ln}: ambiguous delimited data line")
    if len(rows) != len(expected_points_mm):
        raise FieldSamplingError(
            f"{path.name}: {len(rows)} data rows, expected {len(expected_points_mm)}"
        )
    for i, (row, exp) in enumerate(zip(rows, expected_points_mm)):
        if not all(math.isfinite(v) for v in row):
            raise FieldSamplingError(f"{path.name}: non-finite value at row {i}")
        got_mm = [c * 1000.0 for c in row[:3]]
        if any(abs(g - e) > POINT_TOL_MM for g, e in zip(got_mm, exp)):
            raise FieldSamplingError(f"{path.name}: row {i} point {got_mm} != requested {exp}")
        values.append(row[3])
    return values


def _check_app(app: Any, quantity: str, solution: str, excitation: str) -> None:
    sweeps = list(getattr(app, "existing_analysis_sweeps", None) or [])
    if solution not in sweeps:
        raise FieldSamplingError(f"solution {solution!r} not in existing sweeps {sweeps}")
    excs = list(getattr(app, "excitation_names", None) or [])
    if excitation not in excs:
        raise FieldSamplingError(f"excitation {excitation!r} not in {excs}")


def export_samples(
    app: Any,
    archive_dir: str | os.PathLike,
    *,
    quantity: str,
    solution: str,
    frequency_ghz: float,
    points_mm: Sequence[Sequence[float]],
    excitation: str,
    termination: str,
    normalization: str,
    component: str,
    model: str,
    touchstone: str,
) -> Path:
    """Export sampled fields to ``archive_dir/field_samples.json`` (no overwrite)."""
    archive = Path(archive_dir)
    if not archive.is_dir():
        raise FieldSamplingError(f"archive_dir is not a directory: {archive}")
    if quantity not in QUANTITIES:
        raise FieldSamplingError(f"quantity must be one of {sorted(QUANTITIES)}")
    if component not in COMPONENTS:
        raise FieldSamplingError(f"component must be one of {COMPONENTS}")
    solution = _req_str("solution", solution)
    if " : " not in solution:
        raise FieldSamplingError("solution must be 'Setup : Sweep' (e.g. 'Setup1 : LastAdaptive')")
    freq = _finite("frequency_ghz", frequency_ghz)
    if freq <= 0:
        raise FieldSamplingError("frequency_ghz must be > 0")
    excitation = _req_str("excitation", excitation)
    termination = _req_str("termination", termination)
    normalization = _req_str("normalization", normalization)
    points = _validate_points(points_mm)
    model_path = _plain_file(archive, "model", model)
    if model_path.suffix.lower() != ".aedt":
        raise FieldSamplingError("model must be an .aedt file")
    ts_path = _plain_file(archive, "touchstone", touchstone)
    if not _TOUCHSTONE_RE.match(touchstone):
        raise FieldSamplingError("touchstone must be a .sNp file")
    out_path = archive / OUTPUT_NAME
    if out_path.exists():
        raise FileExistsError(f"{out_path} already exists; refusing to overwrite")
    proj = getattr(app, "project_file", None)
    if not proj or Path(proj).resolve() != model_path.resolve():
        raise FieldSamplingError(f"app project {proj!r} is not archive model {model_path}")
    _check_app(app, quantity, solution, excitation)

    model_sha = _sha256(model_path)
    ts_sha = _sha256(ts_path)
    intrinsics = {"Freq": f"{freq!r}GHz", "Phase": "0deg"}
    fr = app.post.ofieldsreporter
    tmp = Path(tempfile.mkdtemp(prefix="fs_", dir=str(_temp_root())))
    created: list[str] = []
    parts: dict[tuple[str, str], list[float]] = {}
    try:
        pts_file = tmp / "pts.pts"
        with open(pts_file, "w", encoding="ascii", newline="\n") as f:
            f.write("Unit=mm\n")
            for p in points:
                f.write(" ".join(repr(c) for c in p) + "\n")
        tag = uuid.uuid4().hex[:8]
        for axis in COMPONENTS:
            for part in ("Real", "Imag"):
                name = f"fs_{tag}_{quantity}{axis}_{part[:2]}"
                fr.CalcStack("clear")
                fr.EnterQty(QUANTITIES[quantity])
                fr.CalcOp(_SCALAR_OPS[axis])
                fr.CalcOp(part)
                fr.AddNamedExpression(name, "Fields")
                created.append(name)
                fld = tmp / f"{axis}{part[:2]}.fld"
                res = app.post.export_field_file(
                    quantity=name,
                    solution=solution,
                    output_file=str(fld),
                    intrinsics=intrinsics,
                    sample_points_file=str(pts_file),
                    export_with_sample_points=True,
                    reference_coordinate_system="Global",
                    export_in_si_system=True,
                    export_field_in_reference=True,
                )
                if not res or not fld.is_file():
                    raise FieldSamplingError(f"field export failed for {name}")
                parts[(axis, part)] = parse_fld(fld, points)
    finally:
        for name in created:
            try:
                fr.DeleteNamedExpr(name)
            except Exception:  # noqa: BLE001 - cleanup only
                pass
        shutil.rmtree(tmp, ignore_errors=True)

    samples = []
    for i, p in enumerate(points):
        comps = {a: complex(parts[(a, "Real")][i], parts[(a, "Imag")][i]) for a in COMPONENTS}
        mag = math.sqrt(sum(abs(c) ** 2 for c in comps.values()))
        c = comps[component]
        phase = None if mag == 0 or abs(c) <= PHASE_NULL_REL * mag else math.degrees(math.atan2(c.imag, c.real))
        samples.append({"xyz_mm": p, "magnitude": mag, "phase_deg": phase})

    doc = {
        "quantity": quantity,
        "solution": solution,
        "frequency_ghz": freq,
        "excitation": excitation,
        "termination": termination,
        "normalization": normalization,
        "component": component,
        "model": model,
        "touchstone": touchstone,
        "model_sha256": model_sha,
        "touchstone_sha256": ts_sha,
        "samples": samples,
    }
    with open(out_path, "x", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return out_path
