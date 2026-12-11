"""Recompute a held-out B-bias power result from native S2P, matched meshes and signed field integrals."""
import json
from pathlib import Path
import numpy as np
from .b_bias_evidence import assess
from .pillbox_power import nodes,copper,power_inwards
from .dual_hybrid_interstage import same_observations
from tools.hfss.hfss_evidence import read_snp,require_passive_reciprocal,require_linear_grid


def field_check(matrix, config, path, protocol, reference_rows, *, individual=False):
    """On the archived native flux vectors, integrate each closed surface and check both port signs."""
    points=[];weights=[]
    metal=copper(config)
    for row in reference_rows:
        p,area=nodes(row['bounds'],metal,row['order'])
        if len(p)!=row['count']:raise ValueError('Wrong box sample count')
        points.append(p);weights.append(area)
    unique,reverse=np.unique(np.round(np.concatenate(points),10),axis=0,return_inverse=True)
    with Path(path).open() as stream:
        if stream.readline().strip()!='Vector data "Real(Poynting)"':raise ValueError('Wrong field quantity')
        raw=np.loadtxt(stream)
    if raw.shape!=(len(unique),6) or not np.isfinite(raw).all():raise ValueError('Missing field coordinates or vectors')
    np.testing.assert_allclose(raw[:,:3],unique*.001,rtol=0,atol=2e-11)
    field=raw[:,3:][reverse];offset=0;values={}
    for row,area in zip(reference_rows,weights,strict=True):
        if offset!=row["first"]:raise ValueError("Different quadrature ordering")
        key=(row["name"],row["h_mm"],row["order"])
        if key in values:raise ValueError("Repeated quadrature")
        values[key]=power_inwards(field[offset:offset+len(area)],area)
        offset+=len(area)
    pairs=sorted((h,o) for h in protocol['box_margins_mm'] for o in protocol['orders'])
    names=('BLoad0R','BLoad1R','P1','P2')
    if len(values)!=len(names)*len(pairs):raise ValueError('Missing registered box or port')
    v=np.asarray([[values[(name,*pair)] for pair in pairs] for name in names])
    reflected,transmitted=abs(matrix[:,0])**2
    target=np.array([-(1-reflected),transmitted])
    if np.any(abs(target)<1e-12):raise ValueError('Undefined reciprocal port scale check')
    err=float(np.max(abs(v[2:]/target[:,None]-1)))
    both=v[:2].sum(axis=0)
    spread=float(np.max(np.ptp(v[:2],axis=1)/np.maximum(v[:2].mean(axis=1),1e-12)))
    good=bool(np.all(v[:2]>0) and both.max()<=-target.sum() and err<=protocol['port_tolerance_relative']
              and spread<=protocol['max_resistor_spread_fraction'])
    return (both,err,good,v) if individual else (both,err,good)


def replay(card, *, individual=False):
    from hub.rag.corpus import path_for,digest,check_native_runs
    d=card["details"];spec=d["b_bias_field_control"]
    check_native_runs(d,4)
    read=lambda k:json.loads(path_for(k).read_bytes())
    reg=read(spec["protocol"]);proposal=read(spec["offer"])["proposal"]
    if reg["pins"][spec["original_offer"]]!=digest(path_for(spec["offer"])):
        raise ValueError("M3 proposal differs from the registered protocol")
    ref=read(spec["field_protocol"])
    rows=read(spec["field_rows"])["rows"];runs={r['arm']:r for r in d['native_runs']}
    if individual:
        from .resistor_site_contrast import SITES,compare_sites
        prereg=read(spec["site_protocol"])
        if (prereg["arms"]!=reg["arms"] or prereg["sites"]!=list(SITES) or prereg["field_mhz"]!=3600
                or prereg["primary_sha256"]!=digest(path_for(spec["protocol"]))
                or prereg["baseline_call_sha256"]!=digest(path_for(spec["site_baseline"]))
                or prereg["scoring_sha256"]!=digest(path_for(spec["site_method"]))
                or prereg["scoring_sha256"]!=digest(Path(__file__).with_name("resistor_site_contrast.py"))
                or not reg["created"]<=prereg["created"]<min(read(r["release"])["released_at"] for r in runs.values())):
            raise ValueError("The individual resistor comparison lacks its presolve registration")
    powers=[];boxes=[];scales=[];checks=[];counts=[];sources=[]
    site_values=[]
    for pair in reg["arms"]:
        pr=[];bx=[];er=[];ck=[]
        sites=[]
        for name,bias in zip(pair,(proposal["reference_b_v"],proposal["candidate_b_v"]),strict=True):
            run=runs[name];rel=read(run['release']);cfg=read(run['configuration']);ex=read(run['field_session'])
            if (rel['pins'][spec['original_protocol']]!=digest(path_for(spec['protocol'])) or
                    rel['pins'][rel['state_config']]!=digest(path_for(run['configuration'])) or reg['created']>rel['released_at'] or
                    cfg['b_v']!=bias or cfg['a_v']!=proposal['a_v'] or cfg['code']!=proposal['code'] or ex['errors'] or
                    ex['drive_w']!=[1,0] or ex['frequency_mhz']!=3600 or ex['solution']!='Metrology : Direct'):
                raise ValueError("Power command, timing, or field excitation differs")
            f,s,p=read_snp(path_for(run['direct']),2);ff,ss,pp=read_snp(path_for(run['field_s2p']),2)
            require_linear_grid(f,3.4,3.6,3);require_passive_reciprocal(s)
            if f!=ff or p!={1:'P1',2:'P2'} or p!=pp:raise ValueError("Field reference planes differ")
            np.testing.assert_allclose(s,ss,atol=1e-10,rtol=0)
            s=np.asarray(s);tot,err,good,v=field_check(s[-1],cfg,path_for(run['field']),ref,rows,individual=True)
            old=read(run['field_checks'])
            if (old['field_sha256']!=digest(path_for(run['field'])) or old['direct_sha256']!=digest(path_for(run['direct']))
                    or old['passed']!=good):raise ValueError("Field integrity or pass classification differs")
            np.testing.assert_allclose(tot,old['net_w'],rtol=0,atol=1e-10)
            np.testing.assert_allclose(err,old['port_scale_relative'],rtol=0,atol=1e-10)
            if individual:
                settings=sorted([h,order] for h in ref['box_margins_mm'] for order in ref['orders'])
                if old['box_pairs']!=settings:
                    raise ValueError("Archived field surfaces are in a different order")
                np.testing.assert_allclose(v,old['individual_w'],rtol=0,atol=1e-10)
                sites.append(v[:2])
            pr.append(abs(s[:,1,0])**2);bx.append(tot);er.append(err);ck.append(good)
            sources.append({k:run[k] for k in ('project','direct','field','field_checks','mesh_identity')})
        counts.append(read(runs[pair[0]]['mesh_identity'])['tets_solved_inside'])
        powers.append(pr);boxes.append(bx);scales.append(er);checks.append(ck)
        site_values.append(sites)
    if len(counts)!=2 or counts[0]>=counts[1]:raise ValueError("Second mesh is not finer")
    score=assess(powers,boxes,scales,checks)
    if not same_observations(score,read(card['source'])['score']):raise ValueError("Field replay differs from archived outcome")
    outcome=dict(case_id=card['id'],observed=score,evidence=sources+[spec['protocol'],spec['offer']],
                decision="Retain the two separately measured signs and their uncertainties before testing any change to a complete code table.")
    if individual:
        outcome["bias_site_contrast"]=compare_sites(site_values,scales,checks)
        outcome["evidence"].extend([spec["site_protocol"],spec["site_baseline"],spec["site_method"]])
    return outcome


def compare_forecast(measured, prediction):
    def verdict(expected, observed):
        if "unresolved" in (expected,observed):return "unresolved"
        return "agrees" if expected==observed else "opposite"
    rows=[]
    for mhz,interval,prior in zip(measured["direct_mhz"],measured["output_difference"],prediction["rows"],strict=True):
        if prior["mhz"]!=mhz:raise ValueError("Forecast and native direct points differ")
        endpoint=prior["ads_endpoint_power_change"]
        direction="increase" if endpoint>0 else "decrease" if endpoint<0 else "unresolved"
        rows.append(dict(mhz=mhz,observed=interval,ads_endpoint_sign=verdict(direction,interval["sign"]),
                    local_tangent_vs_endpoint=verdict(prior["path_envelope"]["sign"],interval["sign"]),
                    native_minus_ads_endpoint=[interval["lower"]-endpoint,interval["upper"]-endpoint]))
    return rows


def prospective(card):
    from hub.rag.corpus import path_for,digest
    d=card["details"];s=d["b_bias_field_control"]
    read=lambda name:json.loads(path_for(name).read_bytes())
    plan=read(s["slope_registration"]);reg=read(s["protocol"]);forecast=read(s["slope_receipt"])
    if (plan["primary_sha256"]!=digest(path_for(s["protocol"])) or plan["forecast_sha256"]!=digest(path_for(s["slope_receipt"]))
            or plan["arms"]!=reg["arms"] or plan["endpoint_v"]!=[4.2,6.] or plan["direct_mhz"]!=reg["direct_mhz"]
            or not reg["created"]<=plan["created"]<min(read(r["release"])["released_at"] for r in d["native_runs"])
            or forecast["prediction"]["notice"]!="电路级预测，未经 HFSS 验证"):
        raise ValueError("Forecast was not frozen for these native releases")
    result=replay(card)
    result["forecast_check"]=compare_forecast(result["observed"],forecast["prediction"])
    result["evidence"].extend([s["slope_registration"],s["slope_receipt"]])
    return result
