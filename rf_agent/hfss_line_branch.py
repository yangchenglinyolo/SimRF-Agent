"""Verify an isolated two-port microstrip coupon before loading its S matrix in a switched branch."""
import json
import re
from pathlib import Path, PureWindowsPath

import numpy as np

from hub.rag.corpus import digest
from tools.hfss.hfss_evidence import read_snp, require_convergence, require_hfss_variation, require_linear_grid, require_passive_reciprocal
from .printed_line_readback import require_saved_line


def check_coupon_readback(readback, geometry, presolve, board, length):
    result=json.loads(Path(readback).read_bytes())
    g=json.loads(Path(geometry).read_bytes())
    if digest(Path(presolve))!=result["model_sha"]:
        raise ValueError("Integrated-line pre-solve model disagrees with its disk readback")
    np.testing.assert_allclose([g["length_mm"],g["width_mm"],g["substrate_mm"],g["copper_thickness_mm"]],
                               [length,1.6,.762,.035],rtol=0,atol=1e-9)
    text=Path(presolve).read_bytes().decode("latin1")
    board_text=Path(board).read_bytes().decode("latin1")
    for raw in [text,board_text]:
        material=re.search(r"\$begin 'RO4350B'(.*?)\$end 'RO4350B'",raw,re.S)
        if (material is None or any(v not in material[1] for v in ["permittivity='3.66'","dielectric_loss_tangent='0.0037'"])
                or not all(v in raw for v in ["ZSize='0.762mm'","ZSize='0.035mm'"])):
            raise ValueError("Coupon and board material or layer thickness differ")
    if text.count("RenormImp='50ohm'")!=2 or text.count("UseIntLine=true")!=2:
        raise ValueError("Missing matched lumped port or integration line")
    if not {"BoundType='Radiation'", "MaxDeltaS=0.001","RangeCount=51","RangeCount=3"}<=set(result["settings"]):
        raise ValueError("Recorded boundary, adaptation or sweep differs")
    outer=result["radiation_faces"]
    if len(set(outer))!=6 or min(outer)<=0:
        raise ValueError("Incomplete radiation surface")
    strip=result["objects"]["Strip"]
    np.testing.assert_allclose(strip,[0,-.8,0,length,.8,.035],rtol=0,atol=1e-8)
    for name,x in [("P1",0),("P2",length)]:
        port=result["ports"][name]
        if len(set(port["ground_signal_faces"]))!=2 or not np.isclose(port["each_face_contact_mm2"],1.6*.035):
            raise ValueError("Port face contact differs from the specified metal")
        coords=require_saved_line(text,name,"IntLine",[port["start_mm"],port["end_mm"]])
        np.testing.assert_allclose(coords,[[x,0,-.7445],[x,0,.0175]],rtol=0,atol=1e-8)
    return dict(length_mm=length,strip_width_mm=g["width_mm"],copper_mm=g["copper_thickness_mm"],
                substrate_mm=g["substrate_mm"],reference_ohm=50,face_contact_mm2=1.6*.035)


def evaluate_coupon(cfg,path,board):
    folder={k:path(v) for k,v in cfg["files"].items()}
    length=cfg["length_mm"]
    meta=check_coupon_readback(folder["readback"],folder["geometry"],folder["presolve"],board,length)
    read=lambda key:json.loads(folder[key].read_bytes())
    marker=read("verified")
    session=read("session")
    decision=read("release")["decision"]
    if (session["errors"] or session["completed"]<session["started"] or session["final_model"]!=digest(folder["project"])
            or session["data"]!=digest(folder["s2p"]) or decision["status"]!="validated" or decision["hfss_budget"]!=1
            or decision["token"]["max_calls"]!=1 or decision["selected_action"]!=cfg["action_id"]):
        raise ValueError("Coupon solve lacks its saved model, sweep, or action release")
    if marker["length_mm"]!=length or "Normal Completion" not in folder["profile"].read_text(errors="replace"):
        raise ValueError("Coupon verification or profile differs")
    convergence=require_convergence(folder["convergence"],target=.001,passes=2,require_current=True)
    if convergence!=marker["converged"]:
        raise ValueError("Coupon adaptation differs from the registered evidence")
    curves=[]
    for key,marker_key,wanted in [("s2p","s2p",51),("direct","direct_s2p",3)]:
        p=folder[key]
        if marker[marker_key]["sha256"]!=digest(p) or marker["model"]["sha256"]!=digest(folder["project"]):
            raise ValueError("Changed HFSS coupon export or model")
        header=p.read_text(encoding="utf-8-sig").splitlines()[:45]
        model_name=next((s.split(":",1)[1].strip() for s in header if re.match(r"^!\s*File:",s)),None)
        if not model_name or PureWindowsPath(model_name)!=PureWindowsPath(marker["model"]["path"]):
            raise ValueError("Coupon Touchstone project reference differs")
        if not str(header[0]).startswith("! Touchstone file exported from HFSS") or not any(re.match(r"^!\s*Design:\s*BypassLine\s*$",s) for s in header):
            raise ValueError("Expected the BypassLine HFSS export")
        freq,s,names=read_snp(p,2)
        require_hfss_variation(p,{"lineLength":length,"lineWidth":meta["strip_width_mm"]})
        require_linear_grid(freq,3.4,3.6,wanted)
        require_passive_reciprocal(s)
        if sorted(names)!=[1,2] or any(str(names[i]).split(":")[0]!=f"P{i}" for i in [1,2]):
            raise ValueError("Different coupon port ordering")
        curves.append(np.asarray(s))
    band,direct=curves
    difference=float(abs(band[[0,25,50]]-direct).max())
    phase=float(np.angle(direct[1,1,0],deg=True))
    db=float(20*np.log10(abs(direct[1,1,0])))
    np.testing.assert_allclose([difference,phase,db],[marker["max_interpolating_direct_difference"],marker["s21_center_deg"],marker["s21_center_db"]],atol=1e-11,rtol=0)
    return dict(**meta,convergence=convergence,fullwave_export_samples=51,direct_solved_frequencies_ghz=[3.4,3.5,3.6],
                sweep_vs_direct_max_complex_delta=difference,direct_center_s21_phase_deg=phase,direct_center_s21_db=db,
                model_sha256=marker["model"]["sha256"],s2p_sha256=marker["s2p"]["sha256"],
                physical_reference="Isolated coupon end faces, PCB stackup. Neither switch nor the board to package transition is in this model.")


def read_power_balance(cfg,bank,resolve):
    """Read a separate network-block calculation and crosscheck its external powers against native ADS."""
    ledger=resolve(cfg["record"]["path"])
    source_bank=resolve(bank["path"])
    if digest(ledger)!=cfg["record"]["sha256"] or digest(source_bank)!=bank["sha256"]:
        raise ValueError("Power ledger or native ADS bank changed")
    record=json.loads(ledger.read_bytes())
    if bank["sha256"] not in {r["sha256"] for r in record["native_ads"]}:
        raise ValueError("Independent power ledger uses a different ADS bank")
    with np.load(source_bank,allow_pickle=False) as ds:
        power=abs(ds["matrices"])**2
        freq=np.rint(ds["frequency_ghz"]*1000).astype(int).tolist()
    for row in record["rows"]:
        tier,code=row["tier"],row["code"]
        ix=freq.index(row["freq_mhz"])
        tran=power[tier,:,:,1,0]
        np.testing.assert_allclose([row["transmitted"],row["reflected"]],[tran[code,ix],power[tier,code,ix,0,0]],atol=1e-8,rtol=0)
        for flag in row["labels"]:
            expected={"code_band_floor":tran.min(),"code_band_peak":tran.max(),"center_floor":tran[:,freq.index(3500)].min()}[flag]
            np.testing.assert_allclose(tran[code,ix],expected,rtol=0,atol=1e-10)
            if flag=="center_floor" and freq[ix]!=3500:raise ValueError("Noncentral power ledger reference")
        net=sum(row["accepted"].values())+row["reflected"]+row["transmitted"]
        np.testing.assert_allclose(net,1,rtol=0,atol=1e-7)
        if min(row["accepted"].values())< -1e-7 or not np.isfinite(row["max_complex_s_error"]) or row["max_complex_s_error"]>2e-7:
            raise ValueError("Inconsistent component power")
    return dict(case=cfg["case"], record=cfg["record"], code=cfg["code"], normalization="Matched incident power 1 W",
        evidence_scope="Readback of hashed independent block-wave calculation. This call separately checks rated codes, frequency, reflection, transmission and 1 W closure against raw ADS. Block powers are read from that calculation.",
        rows=record["rows"])
