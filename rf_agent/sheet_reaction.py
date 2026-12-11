"""Test a two-port change reconstructed from HFSS lumped-sheet terminal voltages."""
import json
from pathlib import Path
import re

import numpy as np

from .dual_hybrid_absorber_l import native_board
from .dual_hybrid_branch_fields import complex_mesh, external_port_errors, integrate, unpack
from .dual_hybrid_point_audit import direct_matrix
from .hfss_basis_matrices import basis_matrices
from tools.hfss.hfss_evidence import read_snp


SHEETS = ("LoadA00", "LoadA01", "LoadA10", "LoadA11")


def block(text, name):
    matches = re.findall(r"\$begin '" + re.escape(name) + r"'(.*?)\$end '" + re.escape(name) + "'", text, re.S)
    if len(matches) != 1:
        raise ValueError(f"Expected one native {name} definition")
    return matches[0]


def device_table(text, name, unit):
    entry = block(block(text, "DesignDatasets"), name)
    if f"DimUnits[2: 'GHz', '{unit}']" not in entry:
        raise ValueError(f"Unexpected {name} dimension")
    count, values = re.findall(r"Points\[(\d+): ([^\]]+)\]", entry)[0]
    samples = np.fromstring(values, sep=",")
    if len(samples) != int(count) or len(samples) % 2:
        raise ValueError(f"Incomplete {name} dataset")
    rows = samples.reshape(-1, 2)
    if not np.isfinite(rows).all() or np.any(np.diff(rows[:, 0]) <= 0) or np.any(rows[:, 1] <= 0):
        raise ValueError(f"Invalid {name} values")
    return rows


def field_state(project, adaptive, original_s2p, receipt, passes, offsets):
    """Return measured peak voltages indexed by transverse cut, sheet and drive port."""
    nominal = direct_matrix(adaptive, [3500])[0]
    mhz, original, roles = read_snp(original_s2p, 2)
    if roles != {1: "P1", 2: "P2"}:
        raise ValueError("Unexpected reference port order")
    np.testing.assert_allclose(original[mhz.index(3.5)], nominal, atol=1e-9, rtol=0)
    raw = project.read_text("latin1")
    geometry, ports = native_board(raw)
    bounds = block(raw, "Boundaries")
    hz = 3_500_000_000
    tables = {}
    for key, unit in (("DtcRA","ohm"),("DtcCA","pF"),("DtcRB","ohm"),("DtcCB","pF")):
        tables[key] = device_table(raw, key, unit)
    physical = {}
    for key, table in tables.items():
        value, = table[table[:, 0] == hz, 1]
        physical[key] = value
    omega = 2 * np.pi * hz
    lines, admittance = {}, []
    for name in SHEETS:
        sheet = block(bounds, name)
        expected = ("'RLC Type'='Serial'", "BoundType='Lumped RLC'", "Resistance='pwl(DtcRA,Freq)'",
                    "Capacitance='pwl(DtcCA,Freq)'", "UseResist=true", "UseInduct=true", "UseCap=true")
        if not all(t in sheet for t in expected):
            raise ValueError(f"Unexpected active branch configuration {name}")
        inductance, = re.findall(r"Inductance='([\d.]+)nH'", sheet)
        positions = re.findall(r"[XYZ]Position='([-\d.eE+]+)(?:mm)?'", block(sheet, "CurrentLine"))
        x, y, z, end_x, end_y, end_z = map(float, positions)
        if x == end_x or (y,z) != (end_y,end_z):
            raise ValueError("Expected an X-oriented physical current line")
        lines[name] = (x, y, z, end_x)
        impedance = physical["DtcRA"] + 1j * (omega * float(inductance) * 1e-9 - 1 / (omega * physical["DtcCA"]))
        admittance.append(1/impedance)
    receipt = Path(receipt)
    rec = json.loads(receipt.read_bytes())
    if (not rec.get("finished") or rec.get("error") or rec["arm"] != project.stem or
            rec["frequency_mhz"] != 3500 or rec["ports"] != ["P1","P2"] or rec["reference_ohms"] != 50 or
            len(rec["drives"]) != 2):
        raise ValueError("Field receipt is incomplete or names a different native experiment")
    voltage = np.empty((len(offsets), len(SHEETS), 2), dtype=complex)
    port_errors = []
    for drive, info in enumerate(rec["drives"]):
        if info["watts"] != ([1,0] if drive == 0 else [0,1]) or info["phase_deg"] != [0,0]:
            raise ValueError("Expected separate 1 W port excitations at zero phase")
        paths = {name + "_3500.aedtplt": receipt.parent/filename for name,filename in info["files"].items()}
        ordered = [drive, 1-drive]
        port_errors.append(external_port_errors(paths, [ports[i] for i in ordered], 3500,
                                                nominal[np.ix_(ordered,ordered)]))
        for k, name in enumerate(SHEETS):
            xyz, field = complex_mesh(paths, name+"X", 3500)
            start, y, z, end = lines[name]
            np.testing.assert_allclose(xyz[:,:,2], z, atol=1e-7, rtol=0)
            for idx, offset in enumerate(offsets):
                cut = integrate(xyz, -field, y+offset, start, end)
                voltage[idx,k,drive] = unpack(cut["value"])
    history = np.array([basis_matrices(p,"Adaptive_1 ",[hz],("P1","P2"),"None")[hz] for p in passes])
    if history.shape != (3,2,2):
        raise ValueError("Expected the three terminal adaptive passes")
    np.testing.assert_allclose(history[-1], nominal, atol=1e-9, rtol=0)
    # Non-A boundary parameters and B bias must be identical before applying a four-sheet model.
    fixed = [re.sub(r"(?m)^\s*(?:ID|ParentBndID|NextUniqueID)=-?\d+\s*$", "", block(bounds, n))
             for n in ("LoadB0","LoadB1","LoadR0","LoadR1")]
    return dict(s=nominal, passes=history, voltage=voltage, y=np.array(admittance), lines=lines,
                geometry=geometry, ports=ports, fixed=fixed, b_tables=[tables["DtcRB"],tables["DtcCB"]],
                calibration=port_errors)


def finite_reaction(delta_y, voltage_before, voltage_after):
    """Peak 1 W-normalized phasors. No conjugation in the reciprocal bilinear product."""
    if voltage_before.shape != voltage_after.shape or voltage_before.ndim != 3:
        raise ValueError("Expected matching cut, sheet and drive axes")
    if voltage_before.shape[1:] != (len(delta_y),2) or not np.isfinite(delta_y).all():
        raise ValueError("A sheet or port is missing")
    if not np.isfinite(voltage_before).all() or not np.isfinite(voltage_after).all():
        raise ValueError("Invalid sheet voltage")
    return -np.einsum("s,ksr,ksd->krd", delta_y, voltage_after, voltage_before) / 4


def pairs(values):
    return np.stack([np.real(values), np.imag(values)], axis=-1).tolist()


def score(before, after, offsets):
    for key in ("geometry","ports","lines","fixed"):
        if before[key] != after[key]:
            raise ValueError(f"Uncontrolled geometry, reference or boundary change in {key}")
    for a, b in zip(before["b_tables"], after["b_tables"], strict=True):
        np.testing.assert_array_equal(a,b)
    predicted = finite_reaction(after["y"] - before["y"], before["voltage"], after["voltage"])
    measured = after["s"] - before["s"]
    population = after["passes"][:,None] - before["passes"][None,:]
    spread = np.max(abs(population - measured),axis=(0,1))
    error = abs(predicted - measured)
    supported = np.max(error, axis=0) <= spread
    return dict(offset_y_mm=offsets, native_change_ri=pairs(measured), projected_change_ri=pairs(predicted),
                absolute_error=error.tolist(), terminal_mesh_spread=spread.tolist(),
                all_cuts_within_mesh_spread=supported.tolist(), changed_sheet_admittance_ri=pairs(after["y"]-before["y"]),
                native_step_deg=float(np.angle(after["s"][1,0]*before["s"][1,0].conjugate(),deg=True)),
                reconstructed_step_deg=np.angle((before["s"][1,0]+predicted[:,1,0])*before["s"][1,0].conjugate(),deg=True).tolist())
