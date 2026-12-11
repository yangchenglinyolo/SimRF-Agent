"""Integrate two tangential HFSS field solutions over different meshes of a planar sheet."""
import json
from pathlib import Path

import numpy as np

from .dual_hybrid_branch_fields import complex_mesh, external_port_errors
from .dual_hybrid_point_audit import direct_matrix
from .sheet_reaction import SHEETS, pairs


def tangential_fields(receipt_x, receipt_y, state):
    files = {}
    for axis, receipt in (("X",receipt_x),("Y",receipt_y)):
        receipt = Path(receipt)
        data = json.loads(receipt.read_bytes())
        np.testing.assert_allclose(direct_matrix(receipt.parent/"adaptive.s2p",[3500])[0],
                                   state["s"], rtol=0, atol=1e-9)
        if (not data.get("finished") or data.get("error") or data["frequency_mhz"] != 3500 or
                data["ports"] != ["P1","P2"] or data["reference_ohms"] != 50 or len(data["drives"]) != 2):
            raise ValueError("Unexpected tangential-field source")
        for port, drive in enumerate(data["drives"]):
            if drive["watts"] != ([1,0] if port == 0 else [0,1]) or drive["phase_deg"] != [0,0]:
                raise ValueError("Unexpected field drive")
            paths = {key+"_3500.aedtplt": receipt.parent / name for key,name in drive["files"].items()}
            order = [port,1-port]
            external_port_errors(paths, [state["ports"][i] for i in order], 3500, state["s"][np.ix_(order,order)])
            for name in SHEETS:
                xyz, field = complex_mesh(paths,name+axis,3500)
                geometry, components = files.setdefault(name, (xyz, {}))
                if not np.array_equal(xyz,geometry):
                    raise ValueError("Field components have different underlying meshes")
                components[axis,port] = field
    return {n:(xyz, np.stack([np.stack([c[a,p] for p in (0,1)],axis=-1) for a in "XY"],axis=-2))
            for n,(xyz,c) in files.items()}


def triangle_integral(first, second):
    """Integrate E_after(r) dot E_before(d) on each intersection, in SI area."""
    import shapely

    a, va = first
    b, vb = second
    if (a.ndim != 3 or b.ndim != 3 or a.shape[1:] != (3,3) or b.shape[1:] != (3,3)
            or va.shape != (*a.shape[:2],2,2) or vb.shape != (*b.shape[:2],2,2)):
        raise ValueError("Expected 3-D face coordinates and two tangential components from both drives")
    for tr in (a,b):
        np.testing.assert_allclose(tr[:,:,2], a[0,0,2], rtol=0, atol=1e-7)
    # Solve the affine basis in a local frame to keep the narrow mesh facets well conditioned.
    def basis(t):
        xy = t[:,:,:2]
        return xy[:,0], np.linalg.inv(xy[:,1:]-xy[:,:1])

    origin_a, inv_a = basis(a)
    origin_b, inv_b = basis(b)
    poly_a, poly_b = [shapely.polygons(t[:,:,:2]) for t in (a,b)]
    tree = shapely.STRtree(poly_a)
    total = np.zeros((2,2), dtype=complex)
    overlap_area = 0.
    for start in range(0,len(poly_b),512):
        ib, ia = tree.query(poly_b[start:start+512], predicate="intersects")
        ib += start
        overlay = shapely.intersection(poly_a[ia],poly_b[ib])
        keep = shapely.area(overlay) > 1e-18
        if not keep.any():
            continue
        ia, ib, overlay = ia[keep], ib[keep], overlay[keep]
        xy, ids = shapely.get_coordinates(overlay, return_index=True)
        begin = np.r_[0,np.flatnonzero(np.diff(ids))+1]
        # Polygon fan from vertex zero. get_coordinates includes the closing vertex.
        i = np.arange(len(xy)-1)
        use = (ids[i] == ids[i+1]) & (i > begin[ids[i]])
        i = i[use]
        faces = ids[i]
        corners = np.stack([xy[begin[faces]],xy[i],xy[i+1]],axis=1)
        d1, d2 = corners[:,1]-corners[:,0], corners[:,2]-corners[:,0]
        area = abs(d1[:,0]*d2[:,1]-d1[:,1]*d2[:,0])/2
        # The product of affine fields is quadratic. These three symmetric quadrature
        # points integrate it exactly on every fan triangle.
        quadrature = .5*corners + corners.sum(axis=1)[:,None,:]/6

        def interpolate(origin, inverse, field, elements):
            bary = (quadrature-origin[elements,None,:]) @ inverse[elements]
            weights = np.concatenate([1-bary.sum(axis=-1,keepdims=True),bary],axis=-1)
            return np.einsum("tqv,tvkp->tqkp",weights,field[elements])

        before = interpolate(origin_a, inv_a, va, ia[faces])
        after = interpolate(origin_b, inv_b, vb, ib[faces])
        total += np.einsum("t,tqkr,tqkd->rd",area,after,before) * (1e-6/3)
        overlap_area += float(area.sum())
    for poly in (poly_a,poly_b):
        np.testing.assert_allclose(overlap_area, shapely.area(poly).sum(), rtol=1e-8, atol=1e-12)
    return total, overlap_area


def surface_score(before, after, first, second, line):
    current_factor = np.zeros((2,2),complex)
    face_factor = np.zeros_like(current_factor)
    sheets = {}
    for idx,name in enumerate(SHEETS):
        d_y = after["y"][idx] - before["y"][idx]
        if d_y == 0:
            continue
        integral, area = triangle_integral(first[name],second[name])
        xyz = first[name][0]
        length = np.ptp(xyz[:,:,0])
        width = np.ptp(xyz[:,:,1])
        np.testing.assert_allclose(area,length*width,rtol=1e-8,atol=1e-12)
        start,_,_,end = before["lines"][name]
        base = -d_y*integral/4
        projected = base*length**2/area
        face_factor += projected
        current_factor += base*(end-start)**2/area
        sheets[name] = dict(area_mm2=area,face_length_mm=length,current_line_length_mm=abs(end-start),
                            face_term_ri=pairs(projected))
    result = {}
    delta = after["s"] - before["s"]
    for label, predicted in (("rectangle",face_factor),("current_line",current_factor)):
        err = abs(predicted - delta)
        uncertainty = np.asarray(line["terminal_mesh_spread"])
        phase = np.angle((before["s"]+predicted)*before["s"].conj(),deg=True)
        result[label] = dict(predicted_ri=pairs(predicted),error=err.tolist(),step_deg=phase.tolist(),
                             within_mesh_spread=(err <= uncertainty).tolist())
    return dict(terms=sheets,**result)
