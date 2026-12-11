"""Integrate HFSS branch-sheet voltages with fixed orientation and a common external reference."""
from pathlib import Path

import numpy as np

from .native_surface import cut, read_mesh
from .dual_hybrid_absorber_l import native_board

def unpack(v):
    return complex(v["real"], v["imag"])

def phasor(v):
    return {"real": float(v.real), "imag": float(v.imag), "magnitude": float(abs(v))}

def relative(upper, lower, uncertainty=(0.0, 0.0)):
    """Upper relative to lower. Suppress phase for a branch indistinguishable from zero."""
    valid = all(abs(v) > max(tol, 1e-12) for v, tol in zip((upper, lower), uncertainty, strict=True))
    return {
        "magnitude_ratio": float(abs(upper / lower)) if abs(lower) > max(uncertainty[1], 1e-12) else None,
        "phase_deg": float(np.angle(upper * lower.conjugate(), deg=True)) if valid else None,
    }

def complex_mesh(paths, stem, mhz):
    t, re = read_mesh(paths[f"{stem}Real_{mhz}.aedtplt"])
    u, im = read_mesh(paths[f"{stem}Imag_{mhz}.aedtplt"])
    if not np.array_equal(t, u):
        raise ValueError("Real and imaginary surface meshes differ")
    return t, re + 1j * im

def integrate(track, values, at, start, end):
    """Oriented SI line integral, with independent cuts on both sides of the requested coordinate."""
    span = sorted((start, end))
    if abs(end-start) <= 1e-7:
        raise ValueError("Zero integration length")
    results = []
    for offset in (-1e-5,1e-5):
        v, covered = cut(track, values, at+offset, span)
        if v is None or abs(covered-(span[1]-span[0])) > 1e-6:
            raise ValueError("The field export does not cover the full integration line")
        results.append(v if end>start else -v)
    return dict(value=phasor(sum(results)/2), sided_difference=float(abs(results[0]-results[1])))

def branch_voltages(paths, gate, frequency, offset_mm=0.0):
    """Integrate on the reference lines or parallel paths at a common transverse offset."""
    sheets = {}
    for kind,stem in (("R","ResistorX"),("B","ReactiveX")):
        tr,field = complex_mesh(paths,stem,frequency)
        for idx in (0,1):
            tag=f"Load{kind}{idx}"
            x,y,z,xe,ye,ze = gate["resolved_load_lines"][tag]["world_mm"]
            mask=abs(tr[:,:,1].mean(axis=1)-y)<1
            if (abs(y-ye)>1e-7 or abs(z-ze)>1e-7 or not mask.any()
                or not np.allclose(tr[mask,:,2],z,rtol=0,atol=1e-7)):
                raise ValueError("Wrong branch sheet orientation or z plane")
            sheets[tag]=integrate(tr[mask],-field[mask],y+offset_mm,x,xe)
    branch=[]
    for idx in (0,1):
        resistor=sheets[f"LoadR{idx}"];reactance=sheets[f"LoadB{idx}"]
        vr,vb=unpack(resistor["value"]),unpack(reactance["value"])
        branch.append(dict(resistor=resistor["value"],reactive=reactance["value"],two_sheet_sum=phasor(vr+vb),
            sum_cut_spread=resistor["sided_difference"]+reactance["sided_difference"],
            reactive_over_resistor=relative(vb,vr,(reactance["sided_difference"],resistor["sided_difference"]))))
    u,l=branch
    uvolt,lvolt=[unpack(k["two_sheet_sum"]) for k in branch]
    pair=relative(uvolt,lvolt,(u["sum_cut_spread"],l["sum_cut_spread"]))
    return u,l,pair

def external_port_errors(paths, ports, frequency, matrix):
    """Compare integrated complex fields with peak terminal voltages for a 1 W, 50-ohm drive."""
    ez_t, ez = complex_mesh(paths, "PortZ", frequency)
    port_errors = []
    for i, line in enumerate(ports):
        x, y, z0, x1, y1, z1 = line
        if not np.allclose((x,y),(x1,y1),rtol=0,atol=1e-7):
            raise ValueError("Port is not a vertical integration line")
        mask = abs(ez_t[:,:,0].mean(axis=1) - x) < 1.5
        if not np.allclose(ez_t[mask,:,1],y,rtol=0,atol=1e-7):
            raise ValueError("Port reference plane differs")
        integral = integrate(ez_t[mask][:,:,[2,0,1]],ez[mask],x,z0,z1)
        target = 10*(1+matrix[0,0] if i==0 else matrix[1,0])
        if abs(target)<1e-8:raise ValueError("Terminal reference too small for relative calibration")
        port_errors.append(float(abs(unpack(integral["value"])-target)/abs(target)))
    if max(port_errors)>1e-4:
        raise ValueError(f"Field excitation or phase convention differs from paired S2P: {port_errors}")
    return port_errors


def branch_record(paths, gate, preset, frequency, matrix):
    boxes, ports = native_board(preset)
    port_errors = external_port_errors(paths, ports, frequency, matrix)
    u,l,pair=branch_voltages(paths,gate,frequency)
    tc,jy=complex_mesh(paths,"ReturnY",frequency)
    b=boxes["BOuter"];sub=boxes["Substrate"];center_y=b["YPosition"]+.5*b["YSize"];left=b["XPosition"];right=left+b["XSize"]
    sheet_current={}
    for surface,z in [("signal",b["ZPosition"]),("ground",sub["ZPosition"])]:
        mask=np.isclose(tc[:,:,2],z,rtol=0,atol=1e-7).all(axis=1)
        if not mask.any():raise ValueError("Missing required current surface")
        sheet_current[surface]=integrate(tc[mask],jy[mask],center_y,left,right)["value"]
    return dict(mhz=frequency,transmission=float(abs(matrix[1,0])**2),reflection=float(abs(matrix[0,0])**2),
        output_phase_deg=float(np.angle(matrix[1,0],deg=True)),port_errors=port_errors,upper=u,lower=l,
        upper_over_lower=pair,cut_y_mm=center_y,width_mm=right-left,surface_current=sheet_current)
