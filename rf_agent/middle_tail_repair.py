"""Keep middle commands fixed through an anchor; distribute the endpoint correction over the tail."""
import numpy as np
from .common_b_power import equal_load_transmission, transmission_coefficients
from .passive_load_power import close_ports
from .intermediate_power_bias import triplet_metrics


def repair(six, a_grid, b_load, volts, original, endpoint, ends):
    original = np.asarray(original, dtype=int)
    start_voltage = int(volts[0])
    if not original[-1] < endpoint <= volts[-1] or len(original)!=128:
        raise ValueError("The middle endpoint must extend the registered grid")
    four = close_ports(six, [4,5], np.stack([b_load,b_load],axis=-1))
    c = transmission_coefficients(four)
    response = equal_load_transmission(tuple(x[:,None] for x in c), a_grid[None])
    options = []
    for anchor in range(len(original)-1):
        offset = original[anchor:] - original[anchor]
        width = int(offset[-1])
        codes = original.copy()
        codes[anchor:] += (2*offset*(endpoint-original[-1])+width)//(2*width)
        wave = np.stack([ends[:,0],response[:,codes-start_voltage],ends[:,1]],axis=1)
        m = triplet_metrics(wave)
        feasible = m['span'] >= 380 and 0 < m['min_step'] and m['max_step'] <= 7 and m['min_power_increment'] > 1e-10
        options.append(dict(anchor=anchor,changed=int(np.sum(codes!=original)),feasible=bool(feasible),
                            a_cv=codes.tolist(),**m))
    valid = [r for r in options if r['feasible']]
    chosen = min(valid,key=lambda r:(r['changed'],r['max_step'],-r['min_power_increment'])) if valid else None
    return dict(eligible=len(valid), selected=chosen,
                rows=[{k:v for k,v in r.items() if k!='a_cv'} for r in options])
