"""Targets mode, step 1: locate a list of sky positions on every exposure/SCA of the simulation.

For each target and each exposure (roll), every SCA is tested with the v0.8 optical model: anchor position, order-1
trace extent on the detector, and whether orders 0/2 land on it. Output: one row per (target, exposure, SCA) where the
order-1 trace touches the detector (within PAD px), with the fraction of the order-1 wavelength range on the detector.
    python targets_locate.py targets.csv [out.parquet]        # csv/parquet with columns id, ra, dec
"""
from rdt import config
import os, sys, glob, re, numpy as np, pandas as pd, asdf
import jax; jax.config.update("jax_enable_x64", True)
from rdt import geometry as G
ROOT=config.DATA_ROOT; NX=4088; PAD=20
wl_all=np.arange(1.00e4,1.93e4,2.0)/1e4
def exposures():
    """exposure id -> (roll_ref, target ra/dec of the pointing) from the L2 headers (one SCA per exposure is enough)"""
    if config.SIM=="flight":   # header pointing (PA = pa_aperture + 60, WFI_CEN target); per-unit alignment is applied in locate()
        from rdt import flight; return flight.exposures()
    out={}
    for d in sorted(glob.glob(f"{ROOT}/r*_0001")):
        E=os.path.basename(d); f=glob.glob(f"{d}/{E}_wfi01_grism_cal.asdf") or glob.glob(f"{d}/{E}_wfi*_grism_cal.asdf")
        if not f: continue
        with asdf.open(f[0],lazy_load=True,memmap=True,ignore_missing_extensions=True) as af:
            m=af.tree["roman"]["meta"]; roll=float(m["wcsinfo"]["roll_ref"])%360; pt=m.get("pointing",{}); tra=float(pt.get("target_ra",10.0)); tdec=float(pt.get("target_dec",0.0))
        out[E]=(roll if roll<180 else roll-360 if roll>350 else roll,tra,tdec)
    return out
def locate(T,exps=None,scas=range(1,19)):
    exps=exps or exposures(); be=G.Backend(); rows=[]
    for E,(roll,tra,tdec) in exps.items():
        pointing=(tra,tdec,roll)
        for sca in scas:
            if config.SIM=="flight":
                from rdt import flight; pointing=flight.unit_pointing(E,sca)
            ch={o:G.Chain(be,sca,pointing,order=o) for o in ("0","1","2")}
            xa,ya=ch["1"].anchor(T.ra.values,T.dec.values)
            for k,(i,q) in enumerate(T.iterrows()):
                x,y=float(xa[k]),float(ya[k])
                if not (np.isfinite(x) and np.isfinite(y)) or abs(x-2044)>4000 or abs(y-2044)>4000: continue
                dx,dy=ch["1"].shifts(x,y,wl_all); g=np.isfinite(dx)&np.isfinite(dy)
                if g.sum()<10: continue
                px=x+dx[g]; py=y+dy[g]; on=(px>=1-PAD)&(px<=NX+PAD)&(py>=1-PAD)&(py<=NX+PAD)
                if on.mean()<0.02: continue
                r=dict(id=q.id,ra=q.ra,dec=q.dec,exposure=E,roll=roll,sca=sca,xa=x,ya=y,anchor_on=bool(1<=x<=NX and 1<=y<=NX),frac_order1=float(on.mean()),
                       x0=float(px.min()),x1=float(px.max()),y0=float(py.min()),y1=float(py.max()))
                for o in ("0","2"):
                    dxo,dyo=ch[o].shifts(x,y,wl_all); go=np.isfinite(dxo)&np.isfinite(dyo)
                    r[f"frac_order{o}"]=float(((x+dxo[go]>=1)&(x+dxo[go]<=NX)&(y+dyo[go]>=1)&(y+dyo[go]<=NX)).mean()) if go.any() else 0.0
                rows.append(r)
    return pd.DataFrame(rows)
if __name__=="__main__":
    f=sys.argv[1]; T=pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f)
    exps=exposures(); print("exposures:",{k:v[0] for k,v in exps.items()})
    L=locate(T,exps); out=sys.argv[2] if len(sys.argv)>2 else f.rsplit(".",1)[0]+"_located.parquet"; L.to_parquet(out,index=False)
    print(L.to_string(index=False)); print("wrote",out)
