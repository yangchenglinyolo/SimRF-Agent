"""Real-reference power-wave balance at the ports of connected passive multiports."""
from collections.abc import Mapping

import numpy as np


def connected_power(blocks: Mapping, links, source, output):
    """Solve b=S a with each internal a paired to the opposite b; external input a=1, output a=0.

    Ports are (block name, zero-based index). All S blocks use the same positive real reference
    impedance and the same power-wave normalization. Other unmatched external ports are rejected
    so that no unreported test load can masquerade as power loss. Positive block power means net
    accepted power; an EM block may include radiation as well as material loss.
    """
    matrices={name:np.asarray(value,dtype=complex) for name,value in blocks.items()}
    if not matrices or any(m.ndim!=2 or m.shape[0]!=m.shape[1] or m.shape[0]==0 or not np.isfinite(m).all()
                           for m in matrices.values()):
        raise ValueError("Expected finite single-frequency square S matrices")
    locations={}
    groups={}
    for key,m in matrices.items():
        offset=len(locations)
        groups[key]=slice(offset,offset+len(m))
        for i in range(len(m)):
            locations[key,i]=offset+i
    if source==output or source not in locations or output not in locations:
        raise ValueError("Two different known external ports are required")
    active={source,output}
    size=len(locations)
    pairing=np.zeros((size,size))
    for a,b in links:
        if a==b or a in active or b in active or a not in locations or b not in locations:
            raise ValueError("A declared connection is ambiguous or reuses an external port")
        ia,ib=locations[a],locations[b]
        pairing[ia,ib]=pairing[ib,ia]=1
        active.update([a,b])
    if active!=set(locations):
        raise ValueError("Unconnected ports require explicit termination blocks")
    network=np.zeros((size,size),complex)
    for key,m in matrices.items():
        network[groups[key],groups[key]]=m
    drive=np.zeros(size,complex);drive[locations[source]]=1
    incident=np.linalg.solve(np.eye(size)-pairing@network,drive)
    outgoing=network@incident
    net=abs(incident)**2-abs(outgoing)**2
    accepted={key:float(net[g].sum()) for key,g in groups.items()}
    reflected=float(abs(outgoing[locations[source]])**2)
    transmitted=float(abs(outgoing[locations[output]])**2)
    residual=float(1-reflected-transmitted-sum(accepted.values()))
    if not np.isfinite(net).all() or abs(residual)>1e-8 or not np.allclose(incident,pairing@outgoing+drive,atol=1e-9,rtol=1e-9):
        raise ValueError("Unresolved internal wave or power balance")
    return dict(reflected=reflected,transmitted=transmitted,accepted=accepted,closure_error=residual,
                s11=outgoing[locations[source]],s21=outgoing[locations[output]])
