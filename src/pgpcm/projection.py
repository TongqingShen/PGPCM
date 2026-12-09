"""PGPCM annual carbon update on a fixed, ordered set of baseline pixels."""
from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np
import torch
from .model import compute_f_tensor, minmax_scale_fixed

CONFIG=Path(__file__).with_name('carbon_input.json')
def configured_alpha():
    return float(json.loads(CONFIG.read_text())['alpha'])

@torch.inference_mode()
def rates(model,alt,mat,ap,k,ph):
    """Compute the five thaw-constrained decomposition rates for one year."""
    device=next(model.parameters()).device
    def column(v):return torch.as_tensor(np.require(v, requirements=['W']),dtype=torch.float32,device=device).reshape(-1,1)
    def scale(v,name):return minmax_scale_fixed(column(v),model.minmax[name]['min'],model.minmax[name]['max'])
    f=compute_f_tensor(column(alt).clamp(0,10))
    q=1+4*model.sigmoid(model.mlp_q(torch.cat([scale(ap,'AP'),scale(ph,'pH')],dim=1)))
    lam=f*column(k)*torch.pow(q,column(mat)/10)
    return lam.cpu().numpy(),q.flatten().cpu().numpy()

@dataclass
class YearResult:
    start:np.ndarray
    end:np.ndarray
    respiration:np.ndarray
    input_mass:np.ndarray
    @property
    def rh_total(self):return self.respiration.sum(axis=1)
    @property
    def net_loss(self):return self.rh_total-self.input_mass
    @property
    def delta_soc(self):return self.input_mass-self.rh_total

def advance(stock,lam,npp,alpha=None):
    """One year, kg C/m2. NaN represents unavailable data, zero is physical."""
    alpha=configured_alpha() if alpha is None else float(alpha)
    if not np.isfinite(alpha) or alpha<0:raise ValueError("invalid alpha")
    c=np.asarray(stock,dtype=np.float64)
    x=np.asarray(lam,dtype=np.float64)
    n=np.asarray(npp,dtype=np.float64)
    if c.ndim!=2 or c.shape[1]!=5 or c.shape!=x.shape or n.shape!=(len(c),):
        raise ValueError("expected matching (pixels,5) layers and (pixels,) NPP")
    if np.any(c<0) or np.any(x<0) or np.any(n<0):raise ValueError("negative stock, rate or NPP")
    valid=np.isfinite(c).all(1)&np.isfinite(x).all(1)
    if alpha:valid &= np.isfinite(n)
    incoming=n*alpha if alpha else np.zeros_like(n)
    old_loss=-np.expm1(-x)
    a=x[:,0]
    retained=np.divide(old_loss[:,0],a,out=np.ones_like(a),where=a!=0)
    # Newly added carbon respired within this year. Series avoids 1 - retained cancellation.
    emitted=1-retained
    small=a<1e-4
    z=a[small]
    emitted[small]=z*(0.5+z*(-1/6+z*(1/24-z/120)))
    end=c*np.exp(-x)
    end[:,0]+=incoming*retained
    rh=c*old_loss
    rh[:,0]+=incoming*emitted
    end[~valid]=np.nan;rh[~valid]=np.nan;incoming[~valid]=np.nan
    return YearResult(c,end,rh,incoming)

def regional(result,area):
    """Area in m2, totals in kg C; include completeness with every total."""
    weights=np.asarray(area,dtype=float)
    if weights.shape!=result.input_mass.shape or not np.all(np.isfinite(weights)&(weights>0)):
        raise ValueError("invalid areas")
    good=np.isfinite(result.input_mass)
    def total(v):return np.sum(weights[good]*v[good]) if good.any() else np.nan
    return dict(valid_pixels=int(good.sum()),missing_pixels=int((~good).sum()),valid_area_m2=weights[good].sum(),
                rh_kg=total(result.rh_total),input_kg=total(result.input_mass),
                net_loss_kg=total(result.net_loss),delta_soc_kg=total(result.delta_soc))

def simulate_years(model,initial,k,ph,drivers,alpha=None,start_year=2020):
    """Stream year and same-grid arrays (MAT, AP, ALT, NPP); retain baseline row identity.
    Yields (year, fluxes/stocks, lambda, Q10, missing variable masks) for spatial or regional output.
    """
    c=np.array(initial,dtype=np.float64,copy=True)
    expected=start_year
    for year,d in drivers:
        if year!=expected:raise ValueError(f"expected {expected}, got {year}")
        v={key:np.asarray(d[key],dtype=float) for key in ('MAT','AP','ALT','NPP')}
        if any(a.shape!=(len(c),) for a in [*v.values(),np.asarray(k),np.asarray(ph)]):raise ValueError("pixel alignment")
        missing={key:~np.isfinite(a) for key,a in v.items()}
        lam,q=rates(model,v['ALT'],v['MAT'],v['AP'],k,ph)
        bad=missing['ALT']|missing['MAT']|missing['AP']|~np.isfinite(k)|~np.isfinite(ph)
        lam[bad]=np.nan
        result=advance(c,lam,v['NPP'],alpha)
        yield year,result,lam,q,missing
        c=result.end
        expected+=1


@torch.inference_mode()
def baseline_parameters(model,frame):
    cols=['C1','C2','C3','C4','C5','ALT','MAT','AP','pH']
    x=frame[cols].to_numpy(dtype='float32', copy=True)
    if not np.isfinite(x).all() or (x[:,:5]<0).any():raise ValueError("Invalid initial state")
    dev=next(model.parameters()).device
    k=np.concatenate([model(torch.as_tensor(x[j:j+65536],device=dev))[1].flatten().cpu().numpy() for j in range(0,len(x),65536)])
    return x[:,:5].astype('float64'),k,x[:,8]

