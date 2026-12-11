"""Select and certify the smallest feasible worst-case step on a monotone voltage sweep."""
import numpy as np


class VoltageStepSearch:
    def __init__(self, grid, base, transmission, tier, fixed):
        self.grid=np.asarray(grid)
        self.base=np.asarray(base)
        z=np.asarray(transmission)
        if (self.grid.ndim!=1 or not np.issubdtype(self.grid.dtype,np.integer) or np.any(np.diff(self.grid)!=1)
                or self.base.ndim!=1 or not np.all(np.isin(self.base,self.grid)) or np.any(np.diff(self.base)<=0)
                or z.ndim!=3 or z.shape[1]!=len(self.grid) or np.min(abs(z))<1e-10 or not np.isfinite(z).all()
                or tier not in ('lo','hi')):
            raise ValueError('Invalid physical voltage, code table, tier or response')
        self.anchors=sorted(set(fixed))
        if self.anchors[0]!=0 or self.anchors[-1]!=len(self.base)-1:
            raise ValueError('Keep both end commands fixed')
        self.old=np.searchsorted(self.grid,self.base)
        phase=np.rad2deg(np.unwrap(np.angle(z),axis=1))
        self.angles=np.ascontiguousarray(phase.transpose(0,2,1).reshape(-1,len(self.grid)))
        if not (np.diff(self.angles,axis=1)>0).all():
            raise ValueError('This search requires strictly increasing phase on each voltage sweep')
        power=abs(z)**2
        self.valid=(power<=.30).all(axis=(0,2)) if tier=='lo' else (
            power>=power[:,self.old].min(axis=1)[:,None,:]-1e-12).all(axis=(0,2))
        self.windows=[]
        for c in range(len(self.base)):
            before=max(i for i in self.anchors if i<=c)
            after=min(i for i in self.anchors if i>=c)
            self.windows.append((self.old[before]+c-before,self.old[after]-(after-c)))

    def predecessors(self,limit):
        # Each phase row increases with voltage. Every allowed previous voltage is in [left[j], j).
        return np.maximum.reduce([np.searchsorted(row,row-limit,side='left') for row in self.angles])

    def feasible(self,limit):
        left=self.predecessors(limit)
        prev=np.zeros(len(left),dtype=bool)
        prev[self.old[0]]=self.valid[self.old[0]]
        for a,b in self.windows[1:]:
            prefix=np.r_[0,np.cumsum(prev)]
            prev=self.valid & (prefix[:-1]>prefix[left])
            prev[:a]=False;prev[b+1:]=False
        return bool(prev[self.old[-1]])

    def select(self,limit):
        """Tie-break feasible paths by changed codes, then total squared centivolt displacement."""
        left=self.predecessors(limit);size=len(left)
        inf=np.iinfo(np.int64).max
        weight=len(self.base)*int(self.grid[-1]-self.grid[0])**2+1
        prior=np.full(size,inf,dtype=np.int64)
        if not self.valid[self.old[0]]:raise ValueError('Initial power constraint')
        prior[self.old[0]]=0
        prev=np.full((len(self.base),size),-1,dtype=int)
        for c,(a,b) in enumerate(self.windows[1:],start=1):
            cost=np.full_like(prior,inf)
            for j in np.flatnonzero(self.valid[a:b+1])+a:
                if left[j]>=j:continue
                i=left[j]+np.argmin(prior[left[j]:j])
                if prior[i]!=inf:
                    delta=int(self.grid[j]-self.base[c])
                    cost[j]=prior[i]+(weight if delta else 0)+delta*delta
                    prev[c,j]=i
            prior=cost
        if prior[self.old[-1]]==inf:return None
        j=int(self.old[-1]);ids=[j]
        for c in range(len(self.base)-1,0,-1):
            j=int(prev[c,j]);ids.append(j)
        ids=np.array(ids[::-1]);cv=self.grid[ids]
        d=np.diff(self.angles[:,ids],axis=1)
        if d.min()<=0 or d.max()>limit+1e-10 or np.any(cv[self.anchors]!=self.base[self.anchors]):
            raise ValueError('Voltage path certificate disagrees with reconstruction')
        return dict(centivolts=cv.tolist(),edits=np.flatnonzero(cv!=self.base).tolist(),squared_centivolts=int(np.sum((cv-self.base)**2)),
                    maximum_deg=float(d.max()),minimum_deg=float(d.min()),limit_deg=limit)

    def minimum_limit(self,maximum_deg=7.):
        top=int(np.floor(maximum_deg*100+1e-8))
        if not self.feasible(top/100):return None
        lo,hi=0,top
        while hi-lo>1:
            trial=(hi+lo)//2
            if self.feasible(trial/100):hi=trial
            else:lo=trial
        return hi/100
