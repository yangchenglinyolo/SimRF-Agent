"""Search fixed B commands tied to the original 3.5 GHz high-tier phase coordinate."""
import numpy as np


def phase_coordinate(reference):
    z=np.asarray(reference)
    if z.shape!=(128,) or not np.isfinite(z).all() or min(abs(z))<1e-10:
        raise ValueError('Expected 128 finite center-frequency reference transmissions')
    phase=np.unwrap(np.angle(z))
    if min(np.diff(phase))<=0:
        raise ValueError('The original center-phase coordinate must be strictly increasing')
    return (phase-phase[0])/(phase[-1]-phase[0])


def schedules(start, ends, coordinate):
    """Integer centivolt commands, with half-up rounding and the same bias on both B loads."""
    return np.floor(start+(np.asarray(ends)[:,None]-start)*coordinate+.5).astype(int)


def score(high, low):
    hi=np.rad2deg(np.unwrap(np.angle(high),axis=1))
    lo=np.rad2deg(np.unwrap(np.angle(low),axis=0))
    shift=360*np.rint(((lo[0]+lo[-1])-(hi[:,0]+hi[:,-1]))/720)
    common=np.minimum(lo[-1],hi[:,-1]+shift)-np.maximum(lo[0],hi[:,0]+shift)
    hstep=np.diff(hi,axis=1);lstep=np.diff(lo,axis=0)
    peak=np.maximum(np.max(abs(hstep),axis=(1,2)),abs(lstep).max())
    minimum=np.minimum(hstep.min(axis=(1,2)),lstep.min())
    power=abs(high)**2
    return common.min(axis=1), minimum, peak, power.min(axis=(1,2)), (power-abs(low)**2).min(axis=(1,2))


def select(bank, grid_cv, ends_cv, low, coordinate, baseline_cv=420):
    """Rank anchored, fixed schedules by power floor; also retain one preserving baseline phase margins."""
    bank, grid, ends, low=map(np.asarray,(bank,grid_cv,ends_cv,low))
    if (grid.ndim!=1 or not np.array_equal(grid,np.arange(grid[0],grid[-1]+1))
            or not np.all(np.isin(ends,grid)) or baseline_cv not in ends or bank.shape!=(len(grid),128,3)
            or low.shape!=(128,3) or not np.isfinite(bank).all() or not np.isfinite(low).all()
            or min(abs(bank).min(),abs(low).min())<1e-10):
        raise ValueError('Invalid fixed-voltage bank or calibration anchors')
    base=score(bank[[baseline_cv-grid[0]]],low)
    best={};counts={'power':0,'margin':0}
    for start in ends:
        commands=schedules(start,ends,coordinate)
        waves=bank[commands-grid[0],np.arange(128)]
        span,minimum,peak,floor,contrast=score(waves,low)
        good=(span>=380)&(minimum>0)&(peak<=7)&(contrast>0)
        for key,mask in [('power',good),('margin',good&(span>=base[0][0]-1e-10)&(peak<=base[2][0]+1e-10))]:
            counts[key]+=int(mask.sum())
            for j in np.flatnonzero(mask):
                excursion=int(np.max(abs(commands[j]-baseline_cv)))
                rank=(float(floor[j]),float(span[j]),-float(peak[j]),-excursion)
                if key not in best or rank>best[key][0]:
                    best[key]=(rank,dict(start_cv=int(start),end_cv=int(ends[j]),codes_cv=commands[j].tolist(),
                             min_span_deg=float(span[j]),peak_step_deg=float(peak[j]),min_step_deg=float(minimum[j]),
                             min_power=float(floor[j]),min_paired_difference=float(contrast[j])))
    if set(best)!=set(counts):
        raise ValueError('The known baseline did not reproduce under the registered selection rules')
    return dict(scanned=len(ends)**2, eligible_counts=counts, choices={k:v[1] for k,v in best.items()})
