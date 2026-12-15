"""GPU basis builder: the coadd-stamp sources of one unit, rendered in batches per stamp-height class with gpu_bases,
plus the PSF-stamp sources from r3_bases (CPU, ONLY_KIND=psf), merged into one npz with the r3_bases layout.

Differences from r3_bases (CPU): trace geometry is evaluated ONCE per source on the full wavelength grid (float64 JAX
on the CPU device), not per bin — the per-bin evaluation carried ~5e-4 px batch-dependent noise.
    source ../env.sh && UNIT_E=... UNIT_SCA=.. UNIT_ROLL=.. SRC=... OUT=r3_bases_<unit>_full_g1.npz python r3_bases_gpu.py
Env: BATCH (sources per render batch, default 48), PSF_NPZ (precomputed PSF-source bases to merge; default: run r3_bases ONLY_KIND=psf).
"""
import os, sys, time, glob, subprocess, numpy as np, pandas as pd, asdf, pyarrow.parquet as pq
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false")
import jax; jax.config.update("jax_enable_x64",True); jax.config.update("jax_compilation_cache_dir",os.environ.get("JAX_CACHE_DIR",os.path.join(os.path.dirname(os.path.abspath(__file__)),"jax_cache"))); jax.config.update("jax_persistent_cache_min_compile_time_secs",0.5)
from rdt import geometry as G, forward_star as F, gpu_bases as GB
from roman_disperser.pipeline import load_sensitivities
from roman_disperser import paths
from roman_disperser.elements import GRISM
ROOT=F.ROOT; E=F.E; SCA=F.SCA; NX=4088; NAT=F.NAT; NATC=F.NATC; HX=F.HX
DLAM=44.0; DS=2.0; BATCH=int(os.environ.get("BATCH","48"))
PSF_MAGMAX=float(os.environ.get("PSF_MAGMAX","20.0")); PSF_R50MAX=float(os.environ.get("PSF_R50MAX","0.30"))
OUT=os.environ.get("OUT",f"r3_bases_{F.UNIT}_full_g1.npz"); SRC=os.environ.get("SRC",f"r3_sources_{F.UNIT}.parquet")
cpu=jax.devices("cpu")[0]
def main():
    t0=time.time(); print("devices:",jax.devices(),"| unit",F.UNIT)
    src=pd.read_parquet(SRC)
    wl_all=np.arange(1.00e4,1.93e4,DS)/1e4; nb=int(np.floor((wl_all[-1]-wl_all[0])*1e4/DLAM)); edges=wl_all[0]+np.arange(nb+1)*DLAM/1e4
    bin_of=np.clip(((wl_all-wl_all[0])*1e4/DLAM).astype(int),0,nb-1); wl_c=0.5*(edges[:-1]+edges[1:])
    FCORR=1.0
    if F.SIM=="flight":
        from rdt import flight as _fl; FCORR=_fl.sens_corr(SCA,wl_all)   # empirical flight/model sensitivity ratio
    sens=np.asarray(load_sensitivities(paths.sensitivity_dir(element=GRISM),SCA,wl_all,["1"])["1"],float)*DS*FCORR
    with jax.default_device(cpu): be=G.Backend(); ch=G.Chain(be,SCA,F.POINTING,order="1")
    CANVAS=os.environ.get("CANVAS")   # "x0,x1,y0,y1" (0-indexed detector px, exclusive upper) -> window mode; default full SCA
    if CANVAS: x0c,x1c,y0c,y1c=[int(v) for v in CANVAS.split(",")]
    else: x0c,y0c,x1c,y1c=0,0,NX,NX
    nxc=x1c-x0c; canvas=(x0c,y0c,x1c,y1c)
    with jax.default_device(cpu): dx0,dy0=ch.shifts(2044.,2044.,wl_all)
    ylo,yhi=np.nanmin(dy0),np.nanmax(dy0); xlo,xhi=np.nanmin(dx0),np.nanmax(dx0)
    if "unit_src" not in src.columns: src=src.assign(unit_src=np.arange(len(src)))
    touch1=(src.ya+yhi>y0c+1-F.HY)&(src.ya+ylo<y1c+1+F.HY)&(src.xa+xhi>x0c+1-HX)&(src.xa+xlo<x1c+1+HX)
    # bright stars: keep if their order-0 or order-2 trace touches the canvas (orders 0/2 are rendered for them)
    magtmp=31.4-2.5*np.log10(src.segment_flux.clip(1e-30)); bright=(src.star&(magtmp<PSF_MAGMAX)&(src.fluxfrac_radius_50<PSF_R50MAX)).values; touch=touch1.values.copy()
    if bright.any():
        for o in ("0","2"):
            with jax.default_device(cpu): cho=G.Chain(be,SCA,F.POINTING,order=o); dxo,dyo=cho.shifts(2044.,2044.,wl_all)
            go=np.isfinite(dxo)&np.isfinite(dyo)
            if go.any():
                ylo_,yhi_,xlo_,xhi_=np.min(dyo[go]),np.max(dyo[go]),np.min(dxo[go]),np.max(dxo[go])
                touch|=bright&((src.ya+yhi_>y0c+1-F.HY)&(src.ya+ylo_<y1c+1+F.HY)&(src.xa+xhi_>x0c+1-HX)&(src.xa+xlo_<x1c+1+HX)).values
    s=src[touch].copy().reset_index(drop=True)
    s["mag"]=31.4-2.5*np.log10(s.segment_flux.clip(1)); print(f"{len(s)} sources touch the canvas")
    ispsf=(s.star&(s.mag<PSF_MAGMAX)&(s.fluxfrac_radius_50<PSF_R50MAX)).values
    # ---- skycell map and coadd handles (as r3_bases); skipped for truth-catalogue stamps
    TRUTH=os.environ.get("STAMPS_FROM","coadd")=="truth"; sfrac=np.ones(len(s))
    SCMAP=[]
    FLIGHT=F.SIM=="flight"; MOS=None
    if FLIGHT and not TRUTH:   # flight data: stamps from the direct-image mosaic, oriented with the unit's own detector axes
        from rdt import flight
        MOS=flight.Mosaic()
        with jax.default_device(cpu): UX,UY=flight.detector_axes(ch,s.ra.values,s.dec.values)
    for c in ([] if (TRUTH or FLIGHT) else glob.glob(f"{ROOT}/r*/*_f158_cat.parquet")):
        scn=c.split("_")[-3]
        if any(scn==m_[0] for m_ in SCMAP): continue
        md=pq.ParquetFile(c).schema_arrow.metadata; sr=md[b"roman.meta.wcsinfo.s_region"].decode(); v=np.array([float(t) for t in sr.replace("POLYGON ICRS","").split()]).reshape(-1,2); SCMAP.append((scn,v,c))
    affs={}; handles={}
    def coadd_of(q):
        best=None
        for scn,v,c in SCMAP:
            if not (v[:,0].min()<q.ra<v[:,0].max() and v[:,1].min()<q.dec<v[:,1].max()): continue
            if scn not in affs: affs[scn]=(F.CatAffine(c),c.replace("_cat.parquet","_coadd.asdf"))
            cx,cy=affs[scn][0].xy(q.ra,q.dec); mrg=min(cx,cy,4999-cx,4999-cy)
            if best is None or mrg>best[1]: best=(scn,mrg)
        if best is None or best[1]<2*HX*(NAT/NATC)+8: return None
        scn=best[0]
        if scn not in handles:
            a_=asdf.open(affs[scn][1],lazy_load=True,memmap=True,ignore_missing_extensions=True); handles[scn]=(a_,a_.tree["roman"]["data"],a_.tree["roman"]["weight"],a_.tree["roman"]["err"])
        return scn
    # ---- geometry once per source (CPU float64), stamps, grouping by hy
    kind=["skip"]*len(s); groups={}; geo={}
    tg=time.time()
    for i,q in s.iterrows():
        if ispsf[i]: kind[i]="psf"; continue
        xa,ya=float(q.xa),float(q.ya)
        with jax.default_device(cpu): dx,dy=ch.shifts(xa,ya,wl_all)
        g=np.isfinite(dx)&np.isfinite(dy)
        if g.sum()<10: continue
        hy=int(np.clip(np.ceil(3*float(q.fluxfrac_radius_50)/NAT),6,20))
        if TRUTH:   # analytic Sersic (or PSF for stars) from the truth catalogue columns n, re, pa, ba
            st,gi,gj,frac=F.stamp_sersic(float(q.n),float(q.re),float(q.pa),float(q.ba),hy,SCA); sfrac[i]=frac
        elif FLIGHT:
            try: st,gi,gj=F.stamp_from_coadd(MOS.data,MOS,q.ra,q.dec,hy=hy,W=MOS.weight,E=MOS.err,ux=UX[i],uy=UY[i],natc=MOS.scale)
            except ValueError: continue
        else:
            scn=coadd_of(q)
            if scn is None: continue
            _,D,W,Er=handles[scn]
            try: st,gi,gj=F.stamp_from_coadd(D,affs[scn][0],q.ra,q.dec,hy=hy,W=W,E=Er)
            except ValueError: continue
        if st.sum()<=0: continue
        kind[i]="coadd"; geo[i]=(np.where(g,dx,0.0),np.where(g,dy,0.0),np.where(g,sens,0.0),st/st.sum(),gi,gj); groups.setdefault(hy,[]).append(i)
    print(f"geometry + stamps for {len(geo)} coadd sources, {int(ispsf.sum())} psf sources: {time.time()-tg:.0f}s")
    for h in handles.values(): h[0].close()
    if MOS is not None: MOS.close()
    # ---- batched rendering per class
    cols_idx=[]; cols_val=[]; cols_src=[]; cols_bin=[]; tr=time.time(); nnz=0
    for hy in sorted(groups):
        ids=groups[hy]
        for k0 in range(0,len(ids),BATCH):
            bb=ids[k0:k0+BATCH]; ns=len(bb)
            stamps=np.stack([geo[i][3] for i in bb]); gi=geo[bb[0]][4]; gj=geo[bb[0]][5]
            xa=np.array([float(s.loc[i].xa) for i in bb]); ya=np.array([float(s.loc[i].ya) for i in bb])
            dx=np.stack([geo[i][0] for i in bb]); dy=np.stack([geo[i][1] for i in bb]); ws=np.stack([geo[i][2] for i in bb])
            patches,plan=GB.render_class(stamps,gj,gi,xa,ya,dx,dy,ws,bin_of,nb); xf0,nxf,y0,nrow=plan
            for b,P in patches.items():
                for k,i in enumerate(bb):
                    idx,val=GB.compact_patch(P[k],xf0[k],y0[k,b],canvas,nxc)
                    if idx.size==0: continue
                    cols_idx.append(idx); cols_val.append(val); cols_src.append(i); cols_bin.append(b); nnz+=idx.size
        print(f"  hy {hy:2d}: {len(ids):4d} sources done, {nnz/1e6:.1f} M nnz, {time.time()-tr:.0f}s",flush=True)
    print(f"coadd sources rendered: {len(set(cols_src))} sources, {len(cols_idx)} columns, {nnz/1e6:.1f} M nnz, {time.time()-tr:.0f}s")
    # ---- PSF sources: batched too (orders 0/1/2; stamps interpolated between STPSF nodes per bin; order-1 across profile
    #      replaced by the empirical one; orders 0/2 and non-empirical order 1 get the pixel box in compaction)
    psf=os.environ.get("PSF_NPZ"); PSF_GPU=os.environ.get("PSF_GPU","1")=="1"
    if psf is None and ispsf.any() and PSF_GPU:
        tp=time.time(); NLAM=8; lam_nodes=np.linspace(1.00,1.93,NLAM); FREE_MAG=20.5
        P=[F.stpsf_stamp(l,SCA)[0] for l in lam_nodes]; gi_p=F.stpsf_stamp(lam_nodes[0],SCA)[1]; gj_p=F.stpsf_stamp(lam_nodes[0],SCA)[2]; P0=[F.stpsf_stamp(l,SCA,filt="GRISM0")[0] for l in lam_nodes]
        nj,ni=P[0].shape; EMP=None
        if os.environ.get("STAMPS","empirical")=="empirical":
            Zp=np.load(os.environ.get("EMPF",f"empirical_profiles_{F.UNIT}.npz")); EMP=dict(x=Zp["x"],prof=Zp["prof"],cls=Zp["class_edges"],bands=Zp["band_edges"])
        def node_interp(nodes,lc):
            k=int(np.clip(np.searchsorted(lam_nodes,lc)-1,0,NLAM-2)); f=(lc-lam_nodes[k])/(lam_nodes[k+1]-lam_nodes[k]); return (1-f)*nodes[k]+f*nodes[k+1]
        def emp_px(lc,mag):
            ci=int(np.clip(np.searchsorted(EMP["cls"][:,1],mag),0,len(EMP["cls"])-1)); bc=EMP["bands"].mean(1)
            k=int(np.clip(np.searchsorted(bc,lc)-1,0,len(bc)-2)); f=np.clip((lc-bc[k])/(bc[k+1]-bc[k]),0,1); p=(1-f)*EMP["prof"][ci,k]+f*EMP["prof"][ci,k+1]
            px=np.interp(gi_p,EMP["x"],p,left=0,right=0); px=np.clip(px,0,None); return px/px.sum()
        with jax.default_device(cpu): chains={o:G.Chain(be,SCA,F.POINTING,order=o) for o in ("0","1","2")}
        sens_o={o:np.asarray(load_sensitivities(paths.sensitivity_dir(element=GRISM),SCA,wl_all,[o])[o],float)*DS*FCORR for o in ("0","1","2")}
        pid=[int(i) for i in np.flatnonzero(ispsf)]; mags=np.array([float(s.loc[i].mag) for i in pid])
        acc={}   # (i,b) -> dict idx->val, merged over orders
        for o in ("0","1","2"):
            items=[i for i,m_ in zip(pid,mags) if (m_<FREE_MAG or o=="1")]
            if not items: continue
            xa=np.array([float(s.loc[i].xa) for i in items]); ya=np.array([float(s.loc[i].ya) for i in items]); dxl=[]; dyl=[]
            for i in items:
                with jax.default_device(cpu): dx,dy=chains[o].shifts(float(s.loc[i].xa),float(s.loc[i].ya),wl_all)
                g=np.isfinite(dx)&np.isfinite(dy); dxl.append(np.where(g,dx,0.0)); dyl.append(np.where(g,dy,0.0))
            dx=np.stack(dxl); dy=np.stack(dyl); ws=np.broadcast_to(sens_o[o],dx.shape)
            nodes=P0 if o=="0" else P; use_box=not (EMP is not None and o=="1")
            def stamp_of_bin(b,o=o,items=items,nodes=nodes):
                st=node_interp(nodes,wl_c[b])
                if EMP is not None and o=="1":
                    along=st.sum(1); along=along/along.sum(); return np.stack([np.outer(along,emp_px(wl_c[b],float(s.loc[i].mag))) for i in items])
                return np.broadcast_to(st,(len(items),)+st.shape)
            patches,plan=GB.render_class_varstamp(stamp_of_bin,nj,ni,gj_p,gi_p,xa,ya,dx,dy,ws,bin_of,nb); xf0,nxf,y0,nrow=plan
            for b,Pb in patches.items():
                for k,i in enumerate(items):
                    idx,val=GB.compact_patch(Pb[k],xf0[k],y0[k,b],canvas,nxc,box=use_box)
                    if idx.size==0: continue
                    acc.setdefault((i,b),[]).append((idx.astype(np.int64),val.astype(np.float64)))
            print(f"  psf order {o}: {len(items)} sources rendered ({time.time()-tp:.0f}s)",flush=True)
        for (i,b),parts in sorted(acc.items()):   # merge the orders' contributions on common pixels (vectorised)
            ii_all=np.concatenate([p[0] for p in parts]); vv_all=np.concatenate([p[1] for p in parts]); ii,inv=np.unique(ii_all,return_inverse=True); vv=np.bincount(inv,weights=vv_all); keep=vv>1e-9*vv.max()
            cols_idx.append(ii[keep].astype(np.int32)); cols_val.append(vv[keep].astype(np.float32)); cols_src.append(i); cols_bin.append(b)
        for i in pid: kind[i]="psf"
        print(f"psf sources batched: {len(pid)} sources, {len(acc)} columns, {time.time()-tp:.0f}s"); psf=""
    if psf is None and ispsf.any():
        psf=OUT.replace(".npz","_psf.npz"); env=dict(os.environ,ONLY_KIND="psf",WINDOW="0",STAMPS=os.environ.get("STAMPS","empirical"),OUT=psf,SRC=SRC)
        tp=time.time(); r=subprocess.run([sys.executable,"-m","rdt.r3_bases"],env=env,capture_output=True,text=True)
        print(f"psf sources via r3_bases ONLY_KIND=psf: {time.time()-tp:.0f}s, rc {r.returncode}");
        if r.returncode: print(r.stderr[-2000:])
    if psf and os.path.exists(psf):
        P=np.load(psf,allow_pickle=True); Sp=pd.DataFrame.from_records(P["sources"])
        if len(Sp)!=len(s) or not np.allclose(Sp.ra.values,s.ra.values): print("WARNING: psf npz source table differs from this build")
        cols_idx+=list(P["idx"]); cols_val+=list(P["val"]); cols_src+=P["src"].tolist(); cols_bin+=P["bin"].tolist()
        for i in np.unique(P["src"]): kind[int(i)]="psf"
    s["kind"]=kind; s["stamp_frac"]=sfrac
    from rdt import bases_io; bases_io.save_flat(OUT,cols_idx,cols_val,cols_src,cols_bin,compressed=os.environ.get("COMPRESS","0")=="1",wl_c=wl_c,edges=edges,canvas=np.array([x0c,y0c,x1c,y1c]),sources=s.to_records(index=False))
    print(f"wrote {OUT}: {len(cols_idx)} columns, {sum(len(c) for c in cols_idx)/1e6:.1f} M nnz, kinds {pd.Series(kind).value_counts().to_dict()}, {time.time()-t0:.0f}s")
if __name__=="__main__": main()
