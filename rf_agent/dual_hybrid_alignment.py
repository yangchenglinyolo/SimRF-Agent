"""Freeze a common absolute phase arc from directly solved controls; reuse interior native anchors."""
import numpy as np

from .dual_hybrid_coverage import trajectory


def align(rows, samples, span=380.):
    curves=[]
    for i,row in enumerate(rows):
        measured=sorted(samples[i],key=lambda entry:entry[0])
        codes=np.array([v[0] for v in measured])
        z=np.array([v[1] for v in measured])
        check=trajectory(codes,z,128)
        if check["sampled_span_deg"] is None or check["reversed_steps"]!=0:
            raise ValueError("The direct HFSS samples do not resolve an ordered negative phase path")
        phi=np.rad2deg(np.unwrap(np.angle(z)))
        if curves:
            phi+=360*round((curves[0][1][0]-phi[0])/360)
        curves.append((codes,phi,measured))
    common_start=min(phi[0] for _,phi,_ in curves)
    common_end=max(phi[-1] for _,phi,_ in curves)
    shared=common_start-common_end
    out=[];aliases={}
    for i,((codes,phi,measured),row) in enumerate(zip(curves,rows)):
        if phi[0]-phi[-1]<span:
            raise ValueError(f"Row {i} has insufficient observed span for the new table")
        # Choose the nearest origin available to all rows. Report any unavoidable offset.
        start=float(np.clip(common_start,phi[-1]+span,phi[0]))
        exact=np.linspace(start,start-span,128)
        src=np.interp(exact,phi[::-1],codes[::-1])
        anchors={0:float(src[0]),127:float(src[-1])}
        for code,value,record in measured:
            ph=float(phi[np.where(codes==code)[0][0]])
            j=round((start-ph)*127/span)
            if 0<j<127 and src[0]<code<src[-1]:
                if j in anchors:raise ValueError("Native samples collide in the new codebook")
                anchors[j]=code;aliases[record]={'power_row':i,'code':j}
            elif j in (0,127) and abs(exact[j]-ph)<1e-7:
                anchors[j]=code;aliases[record]={'power_row':i,'code':j}
        js=np.array(sorted(anchors));cs=np.array([anchors[j] for j in js])
        if np.any(np.diff(cs)<=0):raise ValueError("Native anchor order changed")
        # Adjust locally for code rounding so the interior controls are physically identical.
        residual=cs-src[js]
        src=src+np.interp(np.arange(128),js,residual);src[js]=cs
        if np.any(np.diff(src)<=0): raise ValueError("Duplicate or reversed physical codes")
        caps={}
        for k in ('ca_pf','cb_pf'):
            values=np.asarray(row[k])
            caps[k]=np.round(np.interp(src,np.arange(128),values),6).tolist()
        out.append(dict(target_power=row["target_power"],phase_start_deg=start,source_codes=src.tolist(),
                        requested_relative_phase_deg=(exact-start).tolist(),**caps))
    return dict(rows=out,native_aliases=aliases,shared_original_arc_deg=float(shared),
                origin_spread_deg=max(r['phase_start_deg'] for r in out)-min(r['phase_start_deg'] for r in out))
