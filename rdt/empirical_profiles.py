"""Empirical cross-dispersion profiles of point sources from the frame's own stars (R2/R3 item (a)).

Stacks row cuts along the V08-predicted order-1 traces of stars, phase-binned (no interpolation), in
brightness classes x wavelength bands. The profile is the DATA's (pixel box included once), so stamps
built from it must be point-sampled in the operator (box=False), like coadd stamps.
Output: empirical_profiles_wfi05_exp001.npz  with  x (native px, 0.25 px bins), prof[class, band, x],
class_edges (mag), band_edges (um), n_stars, n_rows.
"""
import numpy as np, pandas as pd, asdf
from rdt import geometry as G, forward_star as F
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT=F.ROOT; E=F.E; SCA=F.SCA; NX=4088; H=10.0; NB=80
CLASSES=[(13.0,17.5),(17.5,19.5)]; BANDS=[(1.00,1.23),(1.23,1.46),(1.46,1.70),(1.70,1.93)]
def fwhm(x,p):
    k=int(np.argmax(p)); h=.5*p[k]; lo=np.where(p[:k]<h)[0]; hi=np.where(p[k:]<h)[0]
    if not len(lo) or not len(hi): return np.nan
    i=lo[-1]; a=x[i]+(h-p[i])/(p[i+1]-p[i])*(x[i+1]-x[i]); j=k+hi[0]; b=x[j-1]+(p[j-1]-h)/(p[j-1]-p[j])*(x[j]-x[j-1]); return b-a
def main():
    import os; src=pd.read_parquet(os.environ.get("SRC",f"r3_sources_{F.UNIT}.parquet")); src["mag"]=31.4-2.5*np.log10(src.segment_flux.clip(1))
    stars=src[(src.fluxfrac_radius_50<0.30)&(src.mag<19.5)&(src.mag>13)&(src.on_sca)].copy()
    # isolation: no source within 3 mag closer than 6 px across the dispersion with overlapping trace
    keep=[]
    for i,q in stars.iterrows():
        nb=src[(np.abs(src.xa-q.xa)<6)&(np.abs(src.ya-q.ya)<880)&(src.index!=i)&(src.mag<q.mag+3)]; keep.append(len(nb)==0)
    stars=stars[np.array(keep)]
    be=G.Backend(); ch=G.Chain(be,SCA,F.POINTING,order="1"); wl=np.linspace(1.0,1.93,900)
    edges=np.linspace(-H,H,NB+1); xc=.5*(edges[:-1]+edges[1:]); prof=np.full((len(CLASSES),len(BANDS),NB),np.nan); nst=np.zeros((len(CLASSES),len(BANDS)),int); nrow=np.zeros_like(nst)
    with asdf.open(F.l2_path(E,SCA),lazy_load=True,memmap=True,ignore_missing_extensions=True) as af:
        data=af.tree["roman"]["data"]; dq=af.tree["roman"]["dq"]; bg=float(np.median(np.asarray(data[1800:1900:7,1800:1900:7],np.float32)))
        for ci,(mlo,mhi) in enumerate(CLASSES):
            cs=stars[(stars.mag>=mlo)&(stars.mag<mhi)]
            for bi,(lo,hi) in enumerate(BANDS):
                SX=[];SV=[];ns=0
                for _,q in cs.iterrows():
                    px,py=ch.trace_at(float(q.xa),float(q.ya),wl); g=np.isfinite(px)&np.isfinite(py)&(wl>=lo)&(wl<hi)
                    if g.sum()<20: continue
                    pxs,pys=px[g]-1,py[g]-1; o=np.argsort(pys); pxs,pys=pxs[o],pys[o]
                    y0,y1=int(np.ceil(pys.min())),int(np.floor(pys.max()))
                    if y1<=y0 or y0<0 or y1>=NX: continue
                    xp_all=np.interp(np.arange(y0,y1+1),pys,pxs); c0=int(np.floor(xp_all.min()-H))-1; c1=int(np.ceil(xp_all.max()+H))+2
                    if c0<0 or c1>NX: continue
                    blk=np.asarray(data[y0:y1+1,c0:c1],np.float32)-bg; dblk=np.asarray(dq[y0:y1+1,c0:c1]); n_=0
                    for i,xp in enumerate(xp_all):
                        xs=np.arange(c0,c1)-xp; m=np.abs(xs)<=H; seg=blk[i][m]
                        if (dblk[i][m]!=0).any() or seg.max()<3*0.29 or seg.sum()<=0: continue
                        SX.append(xs[m]); SV.append(seg/seg.sum()); n_+=1
                    if n_: ns+=1
                if not SX: continue
                X=np.concatenate(SX); V=np.concatenate(SV); idx=np.digitize(X,edges)-1
                p=np.array([np.median(V[idx==k]) if (idx==k).sum()>=10 else np.nan for k in range(NB)])
                g_=np.isfinite(p)
                if g_.sum()<3: continue   # too few rows for this (class, band): leave it undefined, like a class without stars
                p=np.interp(xc,xc[g_],p[g_]); p=np.clip(p,0,None); prof[ci,bi]=p/p.sum(); nst[ci,bi]=ns; nrow[ci,bi]=len(SX)
    np.savez(f"empirical_profiles_{F.UNIT}.npz",x=xc,prof=prof,class_edges=np.array(CLASSES),band_edges=np.array(BANDS),n_stars=nst,n_rows=nrow)
    print(f"{'class':>10s} "+" ".join(f"{lo:.2f}-{hi:.2f}um".rjust(13) for lo,hi in BANDS)+"   (FWHM px / n stars / n rows)")
    for ci,(mlo,mhi) in enumerate(CLASSES):
        print(f"{mlo:4.1f}-{mhi:4.1f} "+" ".join(f"{fwhm(xc,prof[ci,bi]):5.3f}/{nst[ci,bi]:2d}/{nrow[ci,bi]:5d}".rjust(13) for bi in range(len(BANDS))))
    # wing fraction (|x|>1.5 px) per class, band 3
    print("\nwing fraction (|x|>1.5 px) in band 1.46-1.70:",[f"{prof[ci,2][np.abs(xc)>1.5].sum():.3f}" for ci in range(len(CLASSES))])
    fig,axes=plt.subplots(1,len(BANDS),figsize=(5*len(BANDS),4.2))
    for bi,ax in enumerate(axes):
        for ci,(mlo,mhi) in enumerate(CLASSES): ax.plot(xc,prof[ci,bi]/np.nanmax(prof[ci,bi]),lw=1.3,label=f"{mlo:.1f}-{mhi:.1f} ({nst[ci,bi]} stars)")
        ax.set_yscale("log"); ax.set_ylim(2e-4,1.4); ax.set_xlim(-8,8); ax.grid(alpha=.3); ax.set_title(f"{BANDS[bi][0]:.2f}-{BANDS[bi][1]:.2f} um"); ax.set_xlabel("cross-dispersion [px]")
        if bi==0: ax.legend(fontsize=8)
    fig.suptitle("Empirical cross-dispersion profiles from WFI05 exp001's own stars, by brightness class"); fig.tight_layout(); fig.savefig("empirical_profiles_wfi05_exp001.png",dpi=110,bbox_inches="tight"); print("wrote npz + png")
if __name__=="__main__": main()
