"""Compare delivered, reflected and unreturned power on two shared volume meshes."""
import numpy as np
from .b_bias_evidence import sign_interval


def fractions(matrix):
    s = np.asarray(matrix)
    if s.shape[-2:] != (2,2) or not np.isfinite(s).all():
        raise ValueError("Expected finite complex two-port data")
    transmitted, reflected = abs(s[...,1,0])**2, abs(s[...,0,0])**2
    remainder = 1 - reflected - transmitted
    if np.any(remainder < -1e-7):
        raise ValueError("Outgoing power exceeds the matched incident power")
    return np.stack([transmitted,reflected,remainder], axis=-1)


def contrasts(power):
    """The shunt/control difference retains correlation in source dominance across grids."""
    p = np.asarray(power)
    if p.shape != (2,2,3,3) or not np.isfinite(p).all() or np.min(p)<-1e-7:
        raise ValueError("Both commands, two meshes and three direct frequencies required")
    np.testing.assert_allclose(p.sum(axis=-1),1,rtol=0,atol=1e-8)
    delta = p[:,1] - p[:,0]
    values = dict(output=delta[:,:,0],reflection=delta[:,:,1],unreturned=delta[:,:,2],
                  released_remainder_minus_released_reflection=delta[:,:,1]-delta[:,:,2])
    result = {}
    for key, change in values.items():
        variation = abs(change[1]-change[0])
        result[key] = dict(coarse=change[0].tolist(),fine=change[1].tolist(),
            intervals=[sign_interval(v-s,v+s) for v,s in zip(change[1],variation,strict=True)])
    return result
