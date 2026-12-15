"""Circuit-screen a stub at the series-input node of a two-sheet absorber."""
import numpy as np
from .mxd_loads import impedances
from .dual_hybrid_states import loaded

def tee_fixture(core,ghz,ga,gb,stub_y,inductance):
    """The stub sees the sum of resistor-sheet and varactor-sheet voltages for co-directed ports."""
    a1,a2,b=impedances(ghz,ga,gb,phase_l1_nh=inductance,phase_l2_nh=.82)
    ga1=(a1-50)/(a1+50);ga2=(a2-50)/(a2+50)
    gamma=np.stack(np.broadcast_arrays(ga1,ga2,ga1,ga2),axis=-1)[..., :,None]
    keep=[0,1,4,5,8,9];tune=[2,3,6,7]
    sub=core[...,tune,:][...,tune]
    a=np.linalg.solve(np.eye(4)-gamma*sub,gamma*core[...,tune,:][...,keep])
    six=core[...,keep,:][...,keep]+core[...,keep,:][...,tune]@a
    y=np.zeros(np.shape(b)+(2,2),complex)
    y[...,0,0]=1;y[...,1,1]=50/b
    y+=50*np.array(stub_y)[...,None,None]
    single=np.linalg.solve(np.eye(2)+y,np.eye(2)-y)
    both=np.zeros(single.shape[:-2]+(4,4),complex)
    both[...,:2,:2]=single;both[...,2:,2:]=single
    x=np.linalg.solve(np.eye(4)-both@six[...,2:,2:],both@six[...,2:,:2])
    return six[...,:2,:2]+six[...,:2,2:]@x

def tee_circuit(core,ghz,ga,gb,stub_y,inductance):
    a1,a2,b=impedances(ghz,ga,gb,phase_l1_nh=inductance,phase_l2_nh=.82)
    za=1/(1/a1+1/a2);zb=1/(1/(50+b)+stub_y)
    return loaded(core,(za-50)/(za+50),(zb-50)/(zb+50))
