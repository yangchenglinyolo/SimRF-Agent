"""Angular share meeting separate low and high power requirements on the same physical circle."""
import numpy as np


def paired_angular_fraction(waves, low_interval=(0.25, 0.35), high_floor=0.4):
    """Integrate the nearest-actual-code maps of both tiers, including their wrap boundaries."""
    z=np.asarray(waves)
    if (z.ndim!=2 or z.shape[0]!=2 or z.shape[1]==0 or not np.isfinite(z).all() or np.min(abs(z))<=1e-12
            or len(low_interval)!=2 or not np.isfinite([*low_interval,high_floor]).all()
            or not 0<=low_interval[0]<=low_interval[1] or high_floor<0):
        raise ValueError("Expected defined physical phases in two nonempty tiers and nonnegative power bounds")
    edges=[0.,360.];tables=[];errors=[]
    for row in z:
        angles, first=np.unique(np.mod(np.mod(np.angle(row,deg=True),360),360),return_index=True)
        errors.append(float(np.diff(np.r_[angles,angles[0]+360]).max()/2))
        points=np.r_[angles-360,angles,angles+360]
        boundaries=(points[1:]+points[:-1])/2
        edges.extend(boundaries[(boundaries>0)&(boundaries<360)])
        tables.append((points,np.tile(first,3)))
    edges=np.unique(edges);width=np.diff(edges);mid=edges[:-1]+width/2
    chosen=[]
    for points,codes in tables:
        right=np.searchsorted(points,mid)
        dl=mid-points[right-1];dr=points[right]-mid
        ix=np.where((dl<dr)|((dl==dr)&(codes[right-1]<codes[right])),codes[right-1],codes[right])
        chosen.append(ix)
    lo,hi=[abs(z[i,c])**2 for i,c in enumerate(chosen)]
    mask=(lo>=low_interval[0])&(lo<=low_interval[1])&(hi>=high_floor)
    return dict(fraction=float(width[mask].sum()/360),degrees=float(width[mask].sum()),maximum_nearest_error_deg=errors)
