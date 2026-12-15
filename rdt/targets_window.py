"""Targets mode, steps 2+3: windows and window source lists.

For every (target, exposure, SCA) row of targets_locate: the window is the order-1 trace box of the target
(x ± (HX+1), y ± (hy+1), hy = clip(ceil(3 r50/0.11), 6, 20) if the target is in the L4 catalogue else 6) padded by
PADX/PADY and clipped to the detector; the window source list is every L4 source of that unit whose order-1 trace box
(and, for bright stars, order-0/2 boxes) intersects the window, taken from the per-unit source table
(r3_sources_<unit>.parquet, built on the fly with r5_sources' selection if missing). Tiers follow the v6 rule
(free < MAGLIM, else fixed); the target itself is always free.
    python targets_window.py targets_test_located.parquet [out.parquet]
Output rows: target, exposure, sca, window (x0,x1,y0,y1), n_sources, n_free, target_src (index in the unit table), unit tag.
"""
from rdt import config
import os, sys, glob, re, subprocess, numpy as np, pandas as pd, asdf
import jax; jax.config.update("jax_enable_x64", True)
from rdt import geometry as G, forward_star as F
ROOT=config.DATA_ROOT; NX=4088; HX=12; NAT=0.11
PADX=int(os.environ.get("PADX","6")); PADY=int(os.environ.get("PADY","8")); MAGLIM=float(os.environ.get("MAGLIM","23")); FREE_MAG=20.5; GROW=int(os.environ.get("GROW","1")); FULL=int(os.environ.get("FULL","0")); GROWPAD=int(os.environ.get("GROWPAD","300"))
wl_all=np.arange(1.00e4,1.93e4,2.0)/1e4
def unit_tag(E,sca): return F.unit_tag(E,sca) if config.SIM=="flight" else f"{E[16:20]}_wfi{sca:02d}"
def unit_sources(E,sca,roll):
    """per-unit source table (every L4 source whose order-1 trace touches the SCA), cached as r3_sources_<unit>.parquet"""
    f=f"r3_sources_{unit_tag(E,sca)}.parquet"
    if not os.path.exists(f):
        env=dict(os.environ,UNIT_E=E,UNIT_SCA=str(sca),UNIT_ROLL=str(roll)); r=subprocess.run([sys.executable,"-m","rdt.r5_sources"],env=env,capture_output=True,text=True)
        if r.returncode or not os.path.exists(f): raise RuntimeError(r.stderr[-1500:])
    return pd.read_parquet(f)
def trace_box(ch,xa,ya,hy):
    dx,dy=ch.shifts(xa,ya,wl_all); g=np.isfinite(dx)&np.isfinite(dy)
    if g.sum()<10: return None
    return (xa+dx[g].min()-HX-1,xa+dx[g].max()+HX+1,ya+dy[g].min()-hy-1,ya+dy[g].max()+hy+1)
def main(located,out):
    L=pd.read_parquet(located); be=G.Backend(); rows=[]; cache={}
    for _,r in L.iterrows():
        E,sca,roll=r.exposure,int(r.sca),float(r.roll); tag=unit_tag(E,sca)
        if tag not in cache: cache[tag]=unit_sources(E,sca,roll)
        src=cache[tag]; src=src.assign(mag=31.4-2.5*np.log10(src.segment_flux.clip(1)))
        # the target in the unit table (same position within 0.3")
        d=np.hypot((src.ra-r.ra)*np.cos(np.radians(r.dec)),src.dec-r.dec)*3600; k=int(np.argmin(d)); tsrc=k if d[k]<0.3 else -1
        r50=float(src.loc[k].fluxfrac_radius_50) if tsrc>=0 else 0.11; hy=int(np.clip(np.ceil(3*r50/NAT),6,20))
        pointing=F.pointing_of(E,sca,roll); ch1=G.Chain(be,sca,pointing,order="1")
        tb=trace_box(ch1,float(r.xa),float(r.ya),hy)
        if tb is None: continue
        x0=int(max(np.floor(tb[0])-PADX,0)); x1=int(min(np.ceil(tb[1])+PADX+1,NX)); y0=int(max(np.floor(tb[2])-PADY,0)); y1=int(min(np.ceil(tb[3])+PADY+1,NX))
        if x1<=x0 or y1<=y0: continue
        # sources whose boxes intersect the window: order 1 for all; orders 0/2 for bright stars (as r3_bases renders them)
        chains={o:G.Chain(be,sca,pointing,order=o) for o in ("0","2")}
        allbox={}
        for i,q in src.iterrows():
            boxes=[trace_box(ch1,float(q.xa),float(q.ya),int(np.clip(np.ceil(3*float(q.fluxfrac_radius_50)/NAT),6,20)))]
            if q.star and q.mag<FREE_MAG: boxes+=[trace_box(chains[o],float(q.xa),float(q.ya),6) for o in ("0","2")]
            allbox[i]=[b for b in boxes if b is not None]
        inter=lambda b,X0,X1,Y0,Y1: b[0]<X1 and b[1]>X0 and b[2]<Y1 and b[3]>Y0
        if GROW:
            # grow the window to the union of the target box and the full order-1 boxes of the free neighbours that overlap it,
            # padded by GROWPAD (300 px: tested 2026-12-02, reproduces the block solve to 0.1 sigma; a 6-px pad does not)
            gx0,gx1,gy0,gy1=x0,x1,y0,y1
            for i,q in src.iterrows():
                if i==tsrc or q.mag>=MAGLIM or not allbox[i]: continue
                b=allbox[i][0]
                if inter(b,x0,x1,y0,y1): gx0=min(gx0,int(np.floor(b[0])-GROWPAD)); gx1=max(gx1,int(np.ceil(b[1])+GROWPAD+1)); gy0=min(gy0,int(np.floor(b[2])-GROWPAD)); gy1=max(gy1,int(np.ceil(b[3])+GROWPAD+1))
            x0,x1,y0,y1=max(gx0,0),min(gx1,NX),max(gy0,0),min(gy1,NX)
        if FULL: x0,x1,y0,y1=0,NX,0,NX   # test: the whole SCA as the window (must reproduce the block solve)
        sel=[i for i,bx in allbox.items() if any(inter(b,x0,x1,y0,y1) for b in bx)]
        W=src.loc[sel].copy(); W["tier"]=np.where(W.mag<MAGLIM,"free","fixed"); W["is_target"]=W.index==tsrc
        if tsrc>=0: W.loc[tsrc,"tier"]="free"
        rows.append(dict(id=r.id,exposure=E,sca=sca,roll=roll,unit=tag,x0=x0,x1=x1,y0=y0,y1=y1,n_px=(x1-x0)*(y1-y0),n_sources=len(W),n_free=int((W.tier=="free").sum()),target_src=tsrc,hy=hy,frac_order1=r.frac_order1))
        W.to_parquet(os.environ.get("WINPREFIX","targets_win")+f"_{r.id}_{tag}.parquet")
    T=pd.DataFrame(rows); T.to_parquet(out,index=False); print(T.to_string(index=False)); print("wrote",out)
if __name__=="__main__":
    main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else sys.argv[1].replace("_located","_windows"))
