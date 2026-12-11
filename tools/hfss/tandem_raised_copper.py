# -*- coding: ascii -*-
"""Geometry and probes for the two air crossings. Called inside the board builder."""


def add_crossings(geometry, nets, copper):
    actual = {}
    for part in geometry['raised']:
        x,y,z,r,t,top = part['bounds']
        n = part['name']
        box(n, [x,y,r,t], z, top-z, 'copper', copper)
        pts = vertices(n)
        ext = [fn(p[j] for p in pts) for fn in (min,max) for j in range(3)]
        if max(abs(v-u) for v,u in zip(ext,part['bounds'])) > 1e-7:
            raise ValueError('Unexpected riser or roof dimensions '+n)
        actual[n] = ext
    for crossing,tool in zip(geometry['crossings'],geometry['cuts']):
        fold = crossing['fold']
        members = [p['name'] for p in geometry['raised'] if p['name'].startswith(fold)]
        image(fold+'_detail',members,'isometric')
        body = nets[crossing['net']]
        unite([body]+members)
        x,y,z,r,t,top = tool['bounds']
        box(tool['name'], [x,y,r,t],z,top-z,'vacuum','(190 190 190)')
        cut(body,[tool['name']])
        e.Delete(['NAME:Selections','Selections:=',tool['name']])
    return actual


def probe_crossings(geometry, nets):
    actual = {}
    for row in geometry['crossings']:
        fold = row['fold']
        cx,y = row['xy']
        roof = next(p['bounds'] for p in geometry['raised'] if p['name']==fold+'Roof')
        gap = row['gap_mm']
        cloud = []
        for x in (cx-.35*geometry['trace_width_mm'],cx,cx+.35*geometry['trace_width_mm']):
            xyz = [x,y,.035+gap/2.]
            bodies = list(e.GetBodyNamesByPosition(['NAME:Parameters','XPosition:=',mm(xyz[0]),'YPosition:=',mm(xyz[1]),'ZPosition:=',mm(xyz[2])]))
            if any(b in bodies for b in nets.values()):
                raise ValueError('Copper remains in air gap '+fold)
            ids = [face(nets[row['under_net']],[x,y,.035]),face(nets[row['net']],[x,y,roof[2]]),face(nets[row['net']],[x,y,roof[5]])]
            if min(ids)<=0 or len(set(ids))!=3:
                raise ValueError('Unverified crossing faces '+fold)
            cloud.append(dict(x_mm=x,y_mm=y,face_ids=ids,gap_probe=xyz,bodies_at_gap=bodies))
        actual[fold] = dict(roof_bounds=roof,gap_mm=gap,samples=cloud)
    return actual
