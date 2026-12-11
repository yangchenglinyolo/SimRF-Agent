"""Screen a fixed measured two-terminal RF part at either resistor using both native readouts and ADS."""
import importlib
import json
import numpy as np
from hub.rag.corpus import path_for
from tools.hfss.hfss_evidence import read_snp
from .dual_hybrid_point_audit import direct_matrix

NOTICE="电路级预测，未经 HFSS 验证"

def series_impedance(path, ghz):
    """Read Murata's explicitly series-connected two-port and verify its single-element identities."""
    header=path.read_text("ascii")
    if "Measured in Series Mode Connection" not in header or "# Hz S RI R 50" not in header:raise ValueError("Expected Murata series-mode S2P")
    data=np.loadtxt(path,comments=("!","#"))
    if data.ndim!=2 or data.shape[1]!=9 or not np.isfinite(data).all() or not np.all(np.diff(data[:,0])>0):raise ValueError("Invalid measured grid")
    s=data[:,1::2]+1j*data[:,2::2]
    for actual,expected in ((s[:,0],s[:,3]),(s[:,1],s[:,2]),(s[:,0]+s[:,1],1)):
        np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=0)
    f=np.asarray(ghz)*1e9
    if min(f)<data[0,0] or max(f)>data[-1,0]:raise ValueError("Frequency outside measured range")
    s21=np.interp(f,data[:,0],s[:,1])
    z=100*(1/s21-1)
    if np.min(z.real)<0 or np.min(z.imag)<=0:raise ValueError("Not a passive inductive part in this band")
    return z

def equivalent(path,ghz):
    z=series_impedance(path,ghz)
    y=1/50+1/z
    return (1/y.real).tolist(),(-1/(2*np.pi*np.asarray(ghz)*y.imag)).tolist()

def screen(case,parent):
    conf=case["details"];src=json.loads(path_for(conf["fixed_shunt_ads"]).read_bytes())
    replay=json.loads(path_for(conf["resistor_readout"]).read_bytes())
    if replay["case_id"]!=parent["id"] or not all(r["sign_agrees"] for r in replay["observed"]["contrasts"] if r["mhz"] in replay["observed"]["focus_mhz"]):raise ValueError("Unconfirmed resistor contribution")
    full=np.asarray(src["frequency_ghz"]);grid=replay["observed"]["frequency_mhz"];idx=[list(np.rint(1000*full)).index(f) for f in grid];fc=grid.index(3500)
    arms={r["level"]:r for r in parent["details"]["native_runs"] if r["mode"]=="original" and r["kind"]=="probe"}
    convert=importlib.import_module("designs.20261030_ps_rtps_128.rtps_two_stage").stage_2port
    mat={}
    for level,run in arms.items():
        f,s,labels=read_snp(path_for(run["export"]),4);np.testing.assert_allclose(np.array(f)*1000,grid,atol=1e-6,rtol=0)
        if labels!={v:"P"+str(v) for v in range(1,5)}:raise ValueError("Wrong terminal order")
        mat[level]=np.asarray(s)[:,[0,2,3,1],:][:,:,[0,2,3,1]]
    states=replay["observed"]["states"]
    original={lv:np.array([next(r for r in states if r["mode"]=="original" and r["level"]==lv and r["mhz"]==f)["direct_t"] for f in grid]) for lv in arms}
    rows=src["rows"];table=[];focus=[grid.index(f) for f in replay["observed"]["focus_mhz"]]
    target=10**-.5
    for loc,name in sorted({(r["location"],r["part"]) for r in rows}):
        group={r["level"]:r for r in rows if (r["location"],r["part"])==(loc,name)}
        if set(group)!={"low","middle","high"}:raise ValueError("Incomplete ADS commands")
        for r in group.values():
            if any(case["file_sha256"][r[key]]!=r[h] for key,h in (("source","source_sha256"),("net","net_sha256"),("dataset","ds_sha256"))):raise ValueError("Changed screened model")
        path=group["middle"]["source"];z=series_impedance(path_for(path),np.array(grid)/1000);g=(1/(1/50+1/z)-50)/(1/(1/50+1/z)+50)
        native={};ads={}
        for level,m in mat.items():
            zero=np.array([convert(x,0j,0j)[1,0] for x in m]);np.testing.assert_allclose(zero,m[:,3,0],atol=1e-14)
            adj=np.array([convert(x,h if loc=="upper" else 0j,h if loc=="lower" else 0j)[1,0] for x,h in zip(m,g)])
            native[level]=original[level]+abs(adj)**2-abs(zero)**2
            r=group[level];ads[level]=original[level]+(np.asarray(r["power"])-r["base"])[idx]
        def scores(power):
            margin=(power["high"]-power["middle"])-(original["high"]-original["middle"])
            center=abs(original["middle"][fc]-target)-abs(power["middle"][fc]-target)
            return float(min(margin[focus])),float(center)
        a,b=scores(native),scores(ads)
        low=group["low"]
        table.append(dict(location=loc,part=name,source=path,states={k:r["arm"] for k,r in group.items()},ads_cells={k:r["cell"] for k,r in group.items()},
            readout_gain=a[0],ads_gain=b[0],readout_center_error_reduction=a[1],ads_center_error_reduction=b[1],
            low_ads_max_abs_change=float(np.max(abs(np.asarray(low["power"])-low["base"])))))
    ordered=sorted(table,key=lambda r:(min(r["ads_center_error_reduction"],r["readout_center_error_reduction"])>0,
        min(r["readout_gain"],r["ads_gain"]),-r["low_ads_max_abs_change"]),reverse=True)
    r=ordered[0];R,L=equivalent(path_for(r["source"]),full)
    return dict(case_id=case["id"],evidence=replay["evidence"],observed=dict(notice=NOTICE,candidates=ordered),proposal=dict(status="candidate",notice=NOTICE,test="fixed_component_across_one_resistor",
        **{k:r[k] for k in ("location","part","source","states","ads_cells")},frequency_ghz=full.tolist(),effective_r_ohm=R,effective_l_nh=L,
        direct_mhz=sorted(set(grid+[3100,3384,3900])),focus_mhz=replay["observed"]["focus_mhz"],adapt_mhz=3316,
        criterion="Evaluate fixed low, middle and high commands over the full band. Compare the local order at paired direct points and center target error, high floor and low worst error. Retain as a three-command baseline only when these objectives do not regress."))
