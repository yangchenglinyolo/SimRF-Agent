"""ADS editable ideal transmission-line prototypes; run with ADS Python.
No PCB fabrication or EM validation is implied. Phase targets are signed
phase(state_1/reference) in degrees. Ports use a 50-ohm reference.
"""
from __future__ import annotations
import argparse, json, math, os
from pathlib import Path

def synthesize_phase(f1, f2, targets):
    import numpy as np
    from scipy.optimize import least_squares
    if not (math.isfinite(f1) and math.isfinite(f2) and 0 < f1 < f2):
        raise ValueError('Require 0 < f1 < f2')
    if not all(math.isfinite(v) for v in targets): raise ValueError('Nonfinite phase')
    frequencies=np.array([f1,f2])
    target=np.exp(1j*np.deg2rad(targets))
    def scattering(x):
        a=np.ones(2,dtype=complex); b=np.zeros(2,dtype=complex)
        c=b.copy();d=a.copy()
        for z,theta in zip(x[:6],x[6:12]):
            t=np.deg2rad(theta)*frequencies/f1
            ca=np.cos(t); sb=1j*z*np.sin(t); sc=1j*np.sin(t)/z
            a,b,c,d=a*ca+b*sc,a*sb+b*ca,c*ca+d*sc,c*sb+d*ca
        den=a+b/50+c*50+d
        return (a+b/50-c*50-d)/den,2/den
    def residual(x):
        r,t=scattering(x);ref=np.exp(-1j*np.deg2rad(x[12])*frequencies/f1)
        error=t/ref-target
        return np.r_[r.real,r.imag,error.real,error.imag]
    rng=np.random.default_rng(20261027);best=None
    for k in range(48):
        x=np.r_[rng.uniform(30,100,6),rng.uniform(10,140,6),rng.uniform(10,300)]
        result=least_squares(residual,x,bounds=(np.r_[[20]*6,[1]*6,0],np.r_[[120]*6,[179]*6,720]),max_nfev=2200,ftol=1e-12,xtol=1e-12,gtol=1e-12)
        score=float(np.max(np.abs(residual(result.x))))
        if best is None or score<best[0]: best=(score,result.x)
        if score<1e-7: break
    if best[0]>1e-5: raise RuntimeError(f'Synthesis did not meet targets: {best[0]}')
    x=best[1]
    return {'z_ohm':x[:6].tolist(),'e_deg_at_f1':x[6:12].tolist(),'reference_e_deg_at_f1':float(x[12]),'max_residual':best[0]}

def create_schematic(library,cell,components,start,stop,step):
    from keysight.ads.de import db_uu as db
    d=db.create_schematic(f'{library}:{cell}:schematic')
    for index,comp in enumerate(components):
        lib,kind,name,nodes,params,pos=comp
        inst=d.add_instance((lib,kind,'symbol'),pos,name=name)
        for key,value in params.items(): inst.parameters[key].value=str(value)
        pins=sorted(inst.inst_pins,key=lambda p:p.inst_term.term_number)
        if len(pins)!=len(nodes): raise RuntimeError(f'{name}: pin count mismatch')
        for k,(pin,node) in enumerate(zip(pins,nodes)):
            pt=pin.snap_point
            if node == '0':
                d.add_instance(('ads_rflib','GROUND','symbol'),(pt.x,pt.y),name=f'G_{name}_{k}')
                continue
            # Visible wire stubs and named nets, using measured symbol pins.
            if len(pins)>6:
                # High-order N-port symbols also have vertical pins. Horizontal
                # stubs can join adjacent pins; respect each pin's orientation.
                angle=math.radians(pin.get_angle_normalized())
                nearest=min(math.hypot(pt.x-other.snap_point.x,pt.y-other.snap_point.y) for other in pins if other!=pin)
                length=min(.375,nearest/3)
                endpoint=(pt.x+length*math.cos(angle),pt.y+length*math.sin(angle))
            else:
                endpoint=(pt.x+(-.375 if k==0 else .375),pt.y)
            d.add_wire([(pt.x,pt.y),endpoint])
            d.add_net_connection_label(endpoint,'net',node)
    sp=d.add_instance(('ads_simulation','S_Param','symbol'),(-3,8),name='SP1')
    for key,value in {'Start':f'{start:.12g} GHz','Stop':f'{stop:.12g} GHz','Step':f'{step:.12g} GHz'}.items(): sp.parameters[key].value=value
    d.save_design()
    net=d.generate_netlist()
    return net

def divider_components(f):
    components=[]
    def line(name,n1,n2,x,y,z=math.sqrt(2)*50,e=90):
        components.append(('ads_tlines','TLIN',name,[n1,n2],{'Z':f'{z:.12g} Ohm','E':f'{e:.12g}','F':f'{f:.12g} GHz'},(x,y)))
    def port(num,node,x,y): components.append(('ads_simulation','TermG',f'P{num}',[node],{'Num':num,'Z':'50 Ohm'},(x,y)))
    def res(name,n1,n2,x,y): components.append(('ads_rflib','R',name,[n1,n2],{'R':'100 Ohm'},(x,y)))
    port(1,'IN',-3,0)
    for name,n1,n2,x,y in [('A1','IN','A',0,3),('A2','IN','B',0,-3),('B1','A','O2',5,6),('B2','A','O3',5,2),('C1','B','O4',5,-2),('C2','B','O5',5,-6)]: line(name,n1,n2,x,y)
    res('R_A','A','B',3,0);res('R_B','O2','O3',8,4);res('R_C','O4','O5',8,-4)
    for num,y in [(2,6),(3,2),(4,-2),(5,-6)]: port(num,f'O{num}',11,y)
    return components

def phase_components(f,synthesis,reference):
    c=[('ads_simulation','TermG','P1',['N0'],{'Num':1,'Z':'50 Ohm'},(-3,0))]
    z=[50] if reference else synthesis['z_ohm']
    e=[synthesis['reference_e_deg_at_f1']] if reference else synthesis['e_deg_at_f1']
    for i,(zi,ei) in enumerate(zip(z,e)):
        c.append(('ads_tlines','TLIN',f'TL{i+1}',[f'N{i}',f'N{i+1}'],{'Z':f'{zi:.14g} Ohm','E':f'{ei:.14g}','F':f'{f:.14g} GHz'},(i*3,0)))
    c.append(('ads_simulation','TermG','P2',[f'N{len(z)}'],{'Num':2,'Z':'50 Ohm'},(len(z)*3,0)))
    return c

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=['divider','phase'])
    parser.add_argument('--workspace',type=Path,required=True)
    parser.add_argument('--f1',type=float,required=True)
    parser.add_argument('--f2',type=float)
    parser.add_argument('--phase1',type=float)
    parser.add_argument('--phase2',type=float)
    args=parser.parse_args()
    if not math.isfinite(args.f1) or args.f1<=0: parser.error('f1 must be positive GHz')
    if args.kind=='phase' and any(v is None for v in [args.f2,args.phase1,args.phase2]): parser.error('phase requires f2, phase1, phase2')
    root=args.workspace.resolve()
    if root.exists(): raise FileExistsError(f'Preserve existing workspace: {root}')
    synthesis=synthesize_phase(args.f1,args.f2,[args.phase1,args.phase2]) if args.kind=='phase' else None
    from keysight.ads import de
    w=de.create_workspace(root);w.open()
    library='rf_requested_lib'
    de.create_new_library(library,root/library)
    w.add_library(library,root/library,mode=de.LibraryMode.SHARED)
    start=.4*args.f1;stop=1.6*(args.f2 or args.f1);step=(stop-start)/1200
    cells=['wilkinson_1to4'] if args.kind=='divider' else ['phase_reference','phase_shifted']
    nets={}
    for cell in cells:
        comps=divider_components(args.f1) if args.kind=='divider' else phase_components(args.f1,synthesis,cell=='phase_reference')
        nets[cell]=create_schematic(library,cell,comps,start,stop,step)
        (root/f'{cell}.net').write_text(nets[cell],encoding='utf-8')
    manifest={'kind':args.kind,'f1_GHz':args.f1,'f2_GHz':args.f2,'targets_deg':[args.phase1,args.phase2],'library':library,'cells':cells,'model':'ideal_TLIN_and_ideal_R','physical_or_EM_validated':False,'synthesis':synthesis,'sweep_GHz':[start,stop,step]}
    (root/'design_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    w.close()
    print(json.dumps({'workspace':str(root),'cells':cells,'synthesis':synthesis}))
if __name__=='__main__': main()
