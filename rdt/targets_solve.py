"""Targets mode, steps 5+6: window bases (GPU builder in CANVAS mode) and the joint solve of one target's windows
across its units.  One target at a time; units from targets_window.py.

    python targets_solve.py targets_test_windows.parquet m205        # -> targets_out/m205/{joint.npz, models.npz}
Env: PYGPU (python of the GPU env, default romandisp-gpu), MAGLIM, PRIOR_FRAC, CAL, MODELERR as in r5_joint; NPASS (3).
The solve is r5_joint's model on small canvases: free spectrum per master source (union of the windows' free sources,
matched by position), bilinear background per window, v6 prior + curvature, block-Jacobi CG, own base masks
(unit_mask.base_mask cut to the window) and NPASS clip passes with MODELERR weighting.
"""
from rdt import config
import os, sys, time, subprocess, numpy as np, pandas as pd, asdf
from scipy import sparse
from scipy.spatial import cKDTree
from scipy.sparse.linalg import cg, LinearOperator
from rdt.unit_mask import base_mask
from rdt import bases_io
from rdt import forward_star as _F; ROOT=_F.ROOT; NX=4088; SCALE=1e-17; GRID=float(os.environ.get("GRID","128")); LAM_CURV=float(os.environ.get("LAM_CURV","1e-3")); C_AA=2.99792458e18; PIV=15770.0
PYGPU=config.PYGPU
MAGLIM=float(os.environ.get("MAGLIM","23")); PRIOR_FRAC=float(os.environ.get("PRIOR_FRAC","3.0")); CAL=float(os.environ.get("CAL","1.0" if (config.SIM=="flight" and os.path.exists(os.environ.get("RDT_SENS_CORR","flight_sens_corr.npz"))) else "0.80")); MODELERR=float(os.environ.get("MODELERR","0.1")); NPASS=int(os.environ.get("NPASS","3")); CURV_HY=float(os.environ.get("CURV_HY","0"))
T=np.load(config.TEMPLATES); tw=T["wl_A"]
def unit_tag(E,sca): return _F.unit_tag(E,sca) if config.SIM=="flight" else f"{E[16:20]}_wfi{sca:02d}"
def ensure_profiles(E,sca,roll,tag):
    f=f"empirical_profiles_{tag}.npz"
    if os.path.exists(f): return f
    env=dict(os.environ,UNIT_E=E,UNIT_SCA=str(sca),UNIT_ROLL=str(roll)); r=subprocess.run([sys.executable,"-m","rdt.empirical_profiles"],env=env,capture_output=True,text=True)
    if not os.path.exists(f): raise RuntimeError("empirical profiles failed: "+r.stderr[-1500:])
    return f
def build_window_bases(row,tid,outdir):
    E,sca,roll,tag=row.exposure,int(row.sca),float(row.roll),row.unit; out=f"{outdir}/bases_{tag}.npz"
    canvas=f"{int(row.x0)},{int(row.x1)},{int(row.y0)},{int(row.y1)}"
    if os.path.exists(out) and os.path.exists(out+".canvas") and open(out+".canvas").read().strip()==canvas: return out   # reuse only for the same window
    ucache=f"{os.environ.get('UNITCACHE_DIR','unit_bases')}/bases_unit_{tag}.npz"
    if os.path.exists(ucache):   # full-unit bases cached: slice to the window and its source list (no rendering)
        win=os.environ.get("WINPREFIX","targets_win")+f"_{tid}_{tag}.parquet"; W=pd.read_parquet(win)
        Zu=bases_io.load(ucache); Su=pd.DataFrame.from_records(Zu["sources"])   # column src = position in Su; Su.unit_src = unit-table id
        Zw=bases_io.slice_canvas(Zu,(int(row.x0),int(row.y0),int(row.x1),int(row.y1)),NX,src_keep=np.flatnonzero(Su.unit_src.isin(W.index.values).values))
        keep=np.unique(Zw["src"]); remap=-np.ones(len(Su),np.int64); remap[keep]=np.arange(len(keep))
        Sw=Su.iloc[keep].copy().reset_index(drop=True); Sw["is_target"]=W.reindex(Sw.unit_src.values).is_target.fillna(False).values if "is_target" in W.columns else False
        extra={k:Zw[k] for k in Zw if k not in ("idx_flat","val_flat","ptr","src","bin","sources")}
        idx_l,val_l=bases_io.columns(Zw); bases_io.save_flat(out,idx_l,val_l,remap[Zw["src"]],Zw["bin"],sources=Sw.to_records(index=False),**extra); open(out+".canvas","w").write(canvas); return out
    empf=ensure_profiles(E,sca,roll,tag); win=os.environ.get("WINPREFIX","targets_win")+f"_{tid}_{tag}.parquet"
    W=pd.read_parquet(win); W=W.assign(unit_src=W.index.values); tmpf=f"{win}.tmp{os.getpid()}.parquet"; W.to_parquet(tmpf)
    env=dict(os.environ,UNIT_E=E,UNIT_SCA=str(sca),UNIT_ROLL=str(roll),SRC=tmpf,EMPF=empf,OUT=out,CANVAS=f"{int(row.x0)},{int(row.x1)},{int(row.y0)},{int(row.y1)}",XLA_PYTHON_CLIENT_PREALLOCATE="false")
    r=subprocess.run([PYGPU,"-m","rdt.r3_bases_gpu"],env=env,capture_output=True,text=True); os.remove(tmpf)
    if r.returncode or not os.path.exists(out): raise RuntimeError("bases failed: "+r.stderr[-2000:])
    open(out+".canvas","w").write(canvas)
    return out
def bilinear_grid(ny,nx,spacing):
    gy=np.arange(0,ny+spacing,spacing); gx=np.arange(0,nx+spacing,spacing); yy,xx=np.mgrid[0:ny,0:nx]; cols=[]
    for gyv in gy:
        for gxv in gx:
            w=np.clip(1-np.abs(yy-gyv)/spacing,0,None)*np.clip(1-np.abs(xx-gxv)/spacing,0,None); cols.append(sparse.csc_matrix(w.ravel()[:,None]))
    return sparse.hstack(cols,format="csc")
def main(windows,tid):
    t0=time.time(); Wt=pd.read_parquet(windows); R=Wt[(Wt.id==tid)&(Wt.target_src>=0)]; outdir=os.environ.get("OUTDIR",f"targets_out/{tid}"); os.makedirs(outdir,exist_ok=True)   # windows where the target is not in the unit table are skipped
    print(f"target {tid}: {len(R)} windows:",[(r.unit,f"{r.frac_order1:.2f}") for _,r in R.iterrows()])
    units=[]
    for _,r in R.iterrows():
        bf=build_window_bases(r,tid,outdir); units.append((r,bf)); print(f"  bases {r.unit} ok ({time.time()-t0:.0f}s)",flush=True)
    # ---- master list over the windows' free sources
    master=[]; mra=[]; mdec=[]; tree=None; umaps=[]; kept={}; wl_c=None; base_rows=[]
    def base_flam(q):
        fnu=q.segment_flux*1e-32; flam=fnu*C_AA/PIV**2; shape=T["star"] if q.star else T["gal"]; return flam*np.interp(wl_c*1e4,tw,shape)
    for (r,bf) in units:
        Z=bases_io.load(bf); S=pd.DataFrame.from_records(Z["sources"]); wl_c=Z["wl_c"]; S["mag"]=31.4-2.5*np.log10(S.segment_flux.clip(1))
        tier=np.where(S.mag<MAGLIM,"free","fixed"); tier[(S.kind=="skip").values]="skip"
        if "is_target" in S.columns: tier[S.is_target.values & (S.kind!="skip").values]="free"
        S["tier"]=tier; mp={}
        for i,q in S[S.tier=="free"].iterrows():
            m=None
            if tree is not None:
                d,j=tree.query([q.ra*np.cos(np.radians(q.dec)),q.dec]); m=int(j) if d*3600<0.2 else None
            if m is None:
                m=len(master); master.append(dict(ra=q.ra,dec=q.dec,segment_flux=q.segment_flux,fluxfrac_radius_50=q.fluxfrac_radius_50,mag=q.mag,star=bool(q.star),is_target=bool(q.get("is_target",False)))); mra.append(q.ra*np.cos(np.radians(q.dec))); mdec.append(q.dec); tree=cKDTree(np.c_[mra,mdec])
            else: master[m]["is_target"]=master[m]["is_target"] or bool(q.get("is_target",False))
            mp[int(i)]=m
        mcol=np.array([mp.get(int(v),-1) for v in Z["src"]]); 
        for m in np.unique(mcol[mcol>=0]): kept.setdefault(int(m),set()).update(Z["bin"][mcol==m].tolist())
        umaps.append((Z,S,mp))
    nb=len(wl_c); MS=pd.DataFrame(master); nm=len(MS); off=np.zeros(nm+1,int); binlist=[]
    for m in range(nm): ks=np.array(sorted(kept.get(m,[])),int); binlist.append(ks); off[m+1]=off[m]+len(ks)
    nsrc=off[-1]; print(f"master {nm} free sources, {nsrc} spectrum unknowns; target is master #{int(np.flatnonzero(MS.is_target.values)[0]) if MS.is_target.any() else -1}")
    # ---- per-unit design matrices on the window canvases
    A=[];D=[];E_=[];G0=[];FX=[];Wt_=[];B=[];NPX=[]
    for (r,bf),(Z,S,mp) in zip(units,umaps):
        x0,x1,y0,y1=int(r.x0),int(r.x1),int(r.y0),int(r.y1); ny,nx=y1-y0,x1-x0; npx=ny*nx
        cache=f"mask_cache/{r.unit}.npz"
        if os.path.exists(cache): C=np.load(cache); d_full,e_full,good_full=C["d"].astype(np.float64),C["e"].astype(np.float64),C["good"]
        else:
            d_full,e_full,good_full=base_mask(ROOT,r.exposure,int(r.sca)); os.makedirs("mask_cache",exist_ok=True); np.savez(cache,d=d_full.astype(np.float32),e=e_full.astype(np.float32),good=good_full)
        d=d_full.reshape(NX,NX)[y0:y1,x0:x1].ravel(); e=e_full.reshape(NX,NX)[y0:y1,x0:x1].ravel(); good=good_full.reshape(NX,NX)[y0:y1,x0:x1].ravel(); del d_full,e_full,good_full
        d=np.where(good&np.isfinite(d),d,0.0); e=np.where(good&np.isfinite(e),e,0.0)   # flight L2 has NaN pixels: zero-weighted, but 0*NaN would poison the normal equations
        # columns -> master unknowns (free) or fixed rendering, vectorised over the flat arrays
        ncol=len(Z["src"]); mcol=np.array([mp.get(int(v),-1) for v in Z["src"]]); ucol=np.full(ncol,-1,np.int64)
        for m in np.unique(mcol[mcol>=0]):
            sel=np.flatnonzero(mcol==m); pos=np.searchsorted(binlist[m],Z["bin"][sel]); ok=(pos<len(binlist[m]))&(binlist[m][np.minimum(pos,len(binlist[m])-1)]==Z["bin"][sel]); ucol[sel[ok]]=off[m]+pos[ok]
        fcol=np.zeros(ncol)   # fixed-source factor per column
        isfix=(mcol<0)&(S.tier.values[Z["src"]]=="fixed")
        for s_ in np.unique(Z["src"][isfix]):
            q=S.loc[int(s_)]; bf_=base_flam(q)*CAL; sel=np.flatnonzero(isfix&(Z["src"]==s_)); fcol[sel]=bf_[Z["bin"][sel]]
        cole=bases_io.col_of_entry(Z); fi=Z["idx_flat"]; fv=Z["val_flat"].astype(np.float64)
        free_e=ucol[cole]>=0
        Au=sparse.csc_matrix((fv[free_e]*SCALE,(fi[free_e],ucol[cole][free_e])),shape=(npx,nsrc)) if free_e.any() else sparse.csc_matrix((npx,nsrc))
        fix_e=fcol[cole]!=0; fixed=np.bincount(fi[fix_e],weights=fv[fix_e]*fcol[cole][fix_e],minlength=npx) if fix_e.any() else np.zeros(npx)
        A.append(Au); D.append(d); E_.append(e); G0.append(good&(e>0)); FX.append(fixed); Wt_.append(np.where(good&(e>0),1/np.maximum(e,1e-3)**2,0.0)); B.append(bilinear_grid(ny,nx,GRID)); NPX.append(npx)
    print(f"  design matrices built ({time.time()-t0:.0f}s)",flush=True)
    nbk=[b.shape[1] for b in B]; nunk=nsrc+sum(nbk); boff=np.r_[nsrc,nsrc+np.cumsum(nbk)]
    Rprior=np.zeros(nunk); rhs_prior=np.zeros(nunk); Rc_blocks={}
    for m in range(nm):
        j=np.arange(off[m],off[m+1]); ks=binlist[m]
        if len(j)==0: continue
        bf=base_flam(MS.loc[m])*CAL/SCALE; bb=bf[ks]; sig=np.maximum(PRIOR_FRAC*np.abs(bb),PRIOR_FRAC*np.median(np.abs(bf))*0.1+1e-6); Rprior[j]=1/sig**2; rhs_prior[j]=bb/sig**2
        if len(j)>=3:
            Dm=np.zeros((len(j)-2,len(j)))
            for q_ in range(len(j)-2): Dm[q_,q_:q_+3]=[1.,-2.,1.]
            Rc_blocks[m]=Dm.T@Dm
            if CURV_HY>0:   # extended sources: the stamp mixes ~2*hy/4 bins along the dispersion; strengthen their curvature by (hy/6)^2
                hy_=float(np.clip(np.ceil(3*float(MS.loc[m].fluxfrac_radius_50)/0.11),6,20)); Rc_blocks[m]*=max(1.0,(hy_/6.0)**2)**CURV_HY
    x=None
    for it in range(NPASS):
        rhs=np.zeros(nunk); dg=np.zeros(nunk); blocks={m:np.zeros((off[m+1]-off[m],)*2) for m in range(nm)}
        for u,Au in enumerate(A):
            w=Wt_[u]; rr=w*(D[u]-FX[u]); rhs[:nsrc]+=Au.T@rr; rhs[boff[u]:boff[u+1]]=B[u].T@rr
            Aw=Au.copy(); Aw.data=Aw.data**2; dg[:nsrc]+=Aw.T@w; Bw=B[u].copy(); Bw.data=Bw.data**2; dg[boff[u]:boff[u+1]]=Bw.T@w
            Wd=sparse.diags(w)
            for m in range(nm):
                j=np.arange(off[m],off[m+1])
                if len(j)==0: continue
                Mj=Au[:,j]
                if Mj.nnz: blocks[m]+=(Mj.T@Wd@Mj).toarray()
        sc=np.median(dg[:nsrc][dg[:nsrc]>0]) if (dg[:nsrc]>0).any() else 1.0; print(f"  curvature scale sc={sc:.4g} LAM_CURV={LAM_CURV:g}",flush=True)
        pinv={}
        for m in range(nm):
            j=np.arange(off[m],off[m+1])
            if len(j)==0: continue
            Bm=blocks[m]+np.diag(Rprior[j])+(LAM_CURV*sc*Rc_blocks[m] if m in Rc_blocks else 0); pinv[m]=np.linalg.pinv(Bm)
        dgb=np.maximum(dg[nsrc:],1e-30)
        def Av(v):
            out=Rprior*v
            for m in Rc_blocks: j=slice(off[m],off[m+1]); out[j]+=LAM_CURV*sc*(Rc_blocks[m]@v[j])
            for u,Au in enumerate(A):
                mv=Wt_[u]*(Au@v[:nsrc]+B[u]@v[boff[u]:boff[u+1]]); out[:nsrc]+=Au.T@mv; out[boff[u]:boff[u+1]]+=B[u].T@mv
            return out
        def Pv(v):
            out=np.zeros_like(v)
            for m,Pi in pinv.items(): j=slice(off[m],off[m+1]); out[j]=Pi@v[j]
            out[nsrc:]=v[nsrc:]/dgb; return out
        print(f"  pass {it}: normal blocks + preconditioner ready ({time.time()-t0:.0f}s)",flush=True); ncg=[0]
        def _cb(xk): ncg[0]+=1
        x,info=cg(LinearOperator((nunk,nunk),matvec=Av),rhs+rhs_prior,M=LinearOperator((nunk,nunk),matvec=Pv),rtol=1e-8,maxiter=5000,x0=x,callback=_cb); print(f"  pass {it}: cg {ncg[0]} iterations ({time.time()-t0:.0f}s)",flush=True)
        chis=[]
        for u,Au in enumerate(A):
            model=Au@x[:nsrc]+B[u]@x[boff[u]:boff[u+1]]+FX[u]; res=D[u]-model; g=G0[u]&(Wt_[u]>0); chis.append(np.sum(res[g]**2*Wt_[u][g])/max(g.sum(),1))
            if it<NPASS-1:
                sig_eff=np.sqrt(E_[u]**2+(0.1*np.abs(model))**2); clip=G0[u]&(np.abs(res)/sig_eff>5); g2=G0[u]&~clip
                srcmod=np.abs(model-B[u]@x[boff[u]:boff[u+1]]); Wt_[u]=np.where(g2,1/(np.maximum(E_[u],1e-3)**2+(MODELERR*srcmod)**2),0.0)
        print(f"  pass {it}: cg {info}, chi2/px per window {np.round(chis,3).tolist()}  ({time.time()-t0:.0f}s)",flush=True)
    spec={}; err={}
    for m in range(nm):
        full=np.full(nb,np.nan); full[binlist[m]]=x[off[m]:off[m+1]]*SCALE; spec[str(m)]=full
        # per-bin error: block inverse of the final-pass normal block (+ prior + curvature), as r5_errors
        j=np.arange(off[m],off[m+1]); ef=np.full(nb,np.nan)
        if len(j): Bm=blocks[m]+np.diag(Rprior[j])+(LAM_CURV*sc*Rc_blocks[m] if m in Rc_blocks else 0); ef[binlist[m]]=np.sqrt(np.clip(np.diag(np.linalg.pinv(Bm)),0,None))*SCALE
        err[str(m)]=ef
    models={}
    for u,(r,bf) in enumerate(units):
        models[f"model_{r.unit}"]=(A[u]@x[:nsrc]+B[u]@x[boff[u]:boff[u+1]]+FX[u]).astype(np.float32); models[f"good_{r.unit}"]=G0[u]&(Wt_[u]>0); models[f"w_{r.unit}"]=Wt_[u].astype(np.float32); models[f"data_{r.unit}"]=D[u].astype(np.float32)
        models[f"canvas_{r.unit}"]=np.array([int(r.x0),int(r.y0),int(r.x1),int(r.y1)]); mp=umaps[u][2]; models[f"umap_src_{r.unit}"]=np.array(list(mp.keys()),int); models[f"umap_m_{r.unit}"]=np.array(list(mp.values()),int)
    models["bins"]=np.concatenate([binlist[m] for m in range(nm)]).astype(np.int32); models["off"]=off
    np.savez_compressed(f"{outdir}/joint.npz",sources=MS.to_records(index=False),wl_c=wl_c,spec_free=spec,err_free=err,x=x,units=np.array([r.unit for r,_ in units]),off=off,bases=np.array([bf for _,bf in units]))
    np.savez(f"{outdir}/models.npz",**models); print(f"wrote {outdir}/joint.npz ({time.time()-t0:.0f}s)")
if __name__=="__main__": main(sys.argv[1],sys.argv[2])
