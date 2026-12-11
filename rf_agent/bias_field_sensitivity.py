"""Local reciprocal estimate for a common admittance change of two physical tuning sheets."""
import numpy as np
from .tandem_terminal_audit import _mesh,finite_change
from .dual_hybrid_branch_fields import integrate,unpack,phasor
from .b_bias_evidence import sign_interval
from tools.hfss.hfss_evidence import read_snp


NOTICE="电路级预测，未经 HFSS 验证"
SITES=("BLoad0B","BLoad1B")


def slope(s21, delta_y, v, uncertainty):
    """One 1 W drive per external port. Derivative with respect to a dimensionless admittance fraction."""
    v=np.asarray(v,dtype=complex);err=np.asarray(uncertainty,dtype=float)
    if v.ndim!=3 or v.shape[:2]!=(2,2) or v.shape[2]<2 or v.shape!=err.shape or not np.isfinite(v).all() or not np.isfinite(err).all() or np.min(err)<0:
        raise ValueError("Need bounded forward and reverse voltage paths for both sheets")
    if not np.isfinite([s21,delta_y]).all():raise ValueError("Invalid baseline S21 or admittance contrast")
    parts=[];centers=[]
    for k in range(2):
        fo,rev=np.broadcast_arrays(v[0,k,:,None],v[1,k,None,:])
        deriv=finite_change(fo,rev,np.full(fo.shape,delta_y))
        dev=abs(delta_y)*.25*(abs(fo)*err[1,k,None,:]+abs(rev)*err[0,k,:,None]+err[0,k,:,None]*err[1,k,None,:])
        power=2*np.real(np.conj(s21)*deriv)
        radius=2*abs(s21)*dev
        parts.append(dict(site=SITES[k],ds21=phasor(deriv[1,1]),power_slope=float(power[1,1]),
                          path_envelope=sign_interval(float(np.min(power-radius)),float(np.max(power+radius)))))
        centers.append(deriv[1,1])
    total=sum(centers)
    return dict(sites=parts,ds21=phasor(total),power_slope=float(2*np.real(np.conj(s21)*total)),
                path_envelope=sign_interval(sum(p["path_envelope"]["lower"] for p in parts),sum(p["path_envelope"]["upper"] for p in parts)))


def admittance(cfg,mhz):
    c=cfg["curves"];grid=np.asarray(c["frequency_ghz"]);f=mhz/1000
    if np.any(np.diff(grid)<=0) or not grid[0]<=f<=grid[-1]:raise ValueError("Missing device table")
    rp=np.interp(f,grid,c["DtcRB"]);cp=np.interp(f,grid,c["DtcCB"])
    if rp<=0 or cp<=0 or c["equivalent_parallel_l_nh"]!=1.2:raise ValueError("Expected passive parallel sheet model")
    omega=2*np.pi*f
    return 1/rp+1j*(omega*cp*.001-1/(omega*c["equivalent_parallel_l_nh"]))


def read_driven(paths,cfg,rb,matrix,mhz,drive):
    xyz,ez=_mesh(paths,"Ports","Z",drive,mhz)
    port_error=[]
    for i,p in enumerate(cfg["board"]["terminals"][:2]):
        normal="XY".index(p["axis"]);u,v=p["xy"][normal],p["xy"][1-normal]
        mask=np.isclose(xyz[:,:,normal],u,atol=1e-7,rtol=0).all(axis=1)
        val=integrate(xyz[mask][:,:,[2,1-normal,normal]],ez[mask],v,-.7445,.0175)
        target=10*((i==drive-1)+matrix[i,drive-1])
        if abs(target)<1e-10:raise ValueError("Undefined port-voltage control")
        port_error.append(float(abs(unpack(val["value"])-target)/abs(target)))
    tol=max(port_error)
    if tol>.0001:raise ValueError("External voltage and paired S parameters disagree")
    sheets={s["name"]:s for s in cfg["lands"]["sites"]}
    pads={p["name"]:p["bounds"] for p in cfg["lands"]["pads"]}
    xyz,ex=_mesh(paths,"Sheets","X",drive,mhz);volts=[];uncertainties=[]
    for name in SITES:
        sheet=sheets[name];role=rb["roles"][name]
        if (role["mode"]!="Parallel" or role["values"]!={"Resistance":"pwl(DtcRB,Freq)","Inductance":"1.2nH","Capacitance":"pwl(DtcCB,Freq)"}
                or sheet["ends"]!=["Island"+name[:-1],"Ground"]):raise ValueError("Tuner role changed")
        a,b=np.array(role["line"]);x,y,u,t=sheet["bounds"];width=t-y
        np.testing.assert_allclose(role["line"],sheet["current_line"],rtol=0,atol=1e-7)
        verts=np.array(role["vertices"]);lo,hi=verts.min(axis=0),verts.max(axis=0)
        np.testing.assert_allclose([*lo[:2],*hi[:2]],[x,y,u,t],rtol=0,atol=1e-7)
        left,right=pads[sheet["ends"][0]],pads["Pad"+name[:-1]]
        edges=(left[2],right[0])
        if (not x<a[0]<edges[0]<edges[1]<b[0]<u or max(left[1],right[1])>y or min(left[3],right[3])<t
                or len(set(rb["contacts"][name]["faces"]))!=2):raise ValueError("Missing tuner contact")
        np.testing.assert_allclose([(edges[0]-x)*width,(u-edges[1])*width],rb["contacts"][name]["area_each_mm2"],rtol=0,atol=1e-7)
        mask=((xyz>=lo-1e-7)&(xyz<=hi+1e-7)).all(axis=(1,2))
        spans=[(a[0],b[0]),edges,(x,u)]
        cuts=[integrate(xyz[mask],-ex[mask],a[1]+off*width,x0,x1) for x0,x1 in spans for off in (-.25,0,.25)]
        v=np.array([unpack(cut["value"]) for cut in cuts]);side=np.array([cut["sided_difference"]/2 for cut in cuts])
        volts.append(v);uncertainties.append((side+abs(v)*tol)/(1-tol))
    return volts,uncertainties,port_error


def measure(paths,direct,reference,candidate,rb,other_rb,ads):
    f,s,p=read_snp(direct,2)
    if (f!=[3.4,3.5,3.6] or p!={1:"P1",2:"P2"} or reference["b_v"]!=4.2 or candidate["b_v"]!=6.
            or reference["a_v"]!=.98 or reference["code"]!=2 or any(reference[k]!=candidate[k] for k in reference if k not in ("b_v","curves"))
            or {k for k in reference["curves"] if reference["curves"][k]!=candidate["curves"][k]}-{"DtcRB","DtcCB","max_midpoint_impedance_error_ohm"}
            or any(rb[k]!=other_rb[k] for k in ("roles","contacts","ports"))):
        raise ValueError("Not the registered common B-voltage comparison")
    if ads["prediction"]["notice"]!=NOTICE or ads["proposal"]["reference_b_v"]!=4.2 or ads["proposal"]["candidate_b_v"]!=6.:
        raise ValueError("ADS forecast and candidate disagree")
    rows=[];fields=[]
    for ghz,sm in zip(f,np.asarray(s),strict=True):
        mhz=round(1000*ghz);v=[];bounds=[];checks=[]
        for drive in (1,2):
            volts,errors,ports=read_driven(paths,reference,rb,sm,mhz,drive)
            v.append(volts);bounds.append(errors);checks.append(ports)
        dy=admittance(candidate,mhz)-admittance(reference,mhz)
        row=slope(sm[1,0],dy,v,bounds)
        idx=ads["prediction"]["mhz"].index(mhz)
        rows.append(dict(mhz=mhz,delta_y_siemens=phasor(dy),ads_endpoint_power_change=ads["prediction"]["output_change"][idx],**row))
        fields.append(dict(mhz=mhz,source_order=["P1","P2"],site_order=list(SITES),port_voltage_errors=checks,
                           peak_voltage_by_drive_site_path=[[[phasor(z) for z in paths_at_site] for paths_at_site in driven] for driven in v]))
    return dict(observed=dict(voltage_controls=fields),prediction=dict(notice=NOTICE,rows=rows,
                scope="Local tangent at lambda=0 along the straight complex admittance change. Path envelope on one reference mesh. ADS endpoint is a finite step."))
