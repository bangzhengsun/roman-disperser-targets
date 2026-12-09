"""XMM multi-roll stack of per-unit window solves: for each source (catalog_index), rectify the decontaminated 2D along its
order-1 trace in every unit where it is free, combine over units (STACK=median | ivar | nw<K>), extract the matched-filter 1D
with its error, and keep the per-unit joint-fit spectra too.
    SIM=xmm python xmm_stack.py <out.npz> xmm_out/p060_wfi05 xmm_out/p061_wfi05 ...   [IDS=cat1,cat2 to restrict]
Writes <out>.npz: catalog_index, wl_um, stack2d[src,bin,2HW+1] (decontaminated), model2d, nunit, flux_stack/err_stack,
flux_joint_mean/err (inverse-variance mean of the per-unit joint fits), units, and <out>_summary.parquet.
"""
from rdt import config
import os, sys, json, numpy as np, pandas as pd
from rdt import bases_io
import jax; jax.config.update("jax_enable_x64", True)
from rdt import geometry as G
from astropy.io import fits
SCALE=1e-17; HW=12; HWE_MIN=int(os.environ.get("HWE_MIN","2")); DLAM=44.0; NX=4088; STACK=os.environ.get("STACK","median"); NEIGH_K=float(os.environ.get("NEIGH_K","3"))
def unit_arrays(d):
    """everything needed per unit: data, model, good, w, bases (flat), master map, joint spectra, trace chain"""
    J=np.load(f"{d}/joint.npz",allow_pickle=True); M=np.load(f"{d}/models.npz",allow_pickle=True); W=pd.read_parquet(f"{d}/windows.parquet"); r=W.iloc[0]; t=str(r.unit)
    S=pd.DataFrame.from_records(J["sources"]); Z=bases_io.load(f"{d}/bases_{t}.npz"); BS=pd.DataFrame.from_records(Z["sources"]); Wsrc=pd.read_parquet(f"targets_win_{t}_{t}.parquet")
    umap=dict(zip(M[f"umap_src_{t}"].tolist(),M[f"umap_m_{t}"].tolist())); x=J["x"]; off=J["off"]; bins=M["bins"]
    mcol=np.array([umap.get(int(v),-1) for v in Z["src"]]); ucol=np.full(len(mcol),-1,np.int64)
    for m in np.unique(mcol[mcol>=0]):
        sel=np.flatnonzero(mcol==m); ks=bins[off[m]:off[m+1]]; pos=np.searchsorted(ks,Z["bin"][sel]); ok=(pos<len(ks))&(ks[np.minimum(pos,len(ks)-1)]==Z["bin"][sel]); ucol[sel[ok]]=off[m]+pos[ok]
    cole=bases_io.col_of_entry(Z); fi=Z["idx_flat"]; fv=Z["val_flat"].astype(float)*SCALE; valid=ucol[cole]>=0; xe=np.where(valid,x[np.maximum(ucol[cole],0)],0.0); me=mcol[cole]
    data=np.asarray(M[f"data_{t}"],float); model=np.asarray(M[f"model_{t}"],float); good=np.asarray(M[f"good_{t}"]); w=np.asarray(M[f"w_{t}"],float)
    bkg=np.median(model[good&(np.abs(model-np.median(model))<0.1)])
    # catalog_index -> master m (via bases source table unit_src -> window table row)
    cat_of_unit=Wsrc.catalog_index.to_dict(); m_of_cat={}
    for us,m in umap.items():
        c=cat_of_unit.get(int(BS.unit_src[us]) if "unit_src" in BS.columns else us)
        if c is not None: m_of_cat[int(c)]=m
    pointing=(float(os.environ.get("UNIT_RA_"+t,np.nan)) if False else None)
    h=fits.getheader(f"{config.XMM_ROOT}/out_model/{r.exposure}/grism_{r.exposure}_detSCA{int(r.sca):02d}.fits")
    ch=G.Chain(G.V08Backend(),int(r.sca),(h["WFICENRA"],h["HIERARCH WFICENDEC"],h["WFICENPA"]),order="1")
    nm=len(off)-1; order=np.argsort(me,kind="stable"); me_s=me[order]; bounds=np.searchsorted(me_s,np.arange(-1,nm+1))   # entries of master m: order[bounds[m+1]:bounds[m+2]] (sized by the master count, not by the max index present)
    return dict(tag=t,J=J,wl=J["wl_c"],spec=J["spec_free"].item(),err=J["err_free"].item(),data=data,model=model,good=good,w=w,bkg=bkg,fi=fi,fv=fv,xe=xe,me=me,valid=valid,cole=cole,
                m_of_cat=m_of_cat,Wsrc=Wsrc,ch=ch,bincol=Z["bin"],mcol=mcol,order=order,bounds=bounds)
def rectify(U,cat,HWy=HW):
    m=U["m_of_cat"][cat]; q=U["Wsrc"][U["Wsrc"].catalog_index==cat].iloc[0]; wl=U["wl"]; nb=len(wl); edges=np.r_[wl[0]-DLAM/2e4,wl+DLAM/2e4]
    sel_e=U["order"][U["bounds"][m+1]:U["bounds"][m+2]]   # this source's base entries
    if len(sel_e)==0: return None
    ii=U["fi"][sel_e]; vv_=U["fv"][sel_e]; xe=U["xe"][sel_e]; ce=U["cole"][sel_e]
    # trace bounding box
    wlg=np.linspace(1.0,1.93,400); dx,dy=U["ch"].shifts(float(q.xa),float(q.ya),wlg); o_=np.argsort(dy); g=np.isfinite(dx)&np.isfinite(dy)
    if g.sum()<10: return None
    x0=int(max(np.floor(q.xa+dx[g].min())-HW-2,0)); x1=int(min(np.ceil(q.xa+dx[g].max())+HW+3,NX)); y0=int(max(np.floor(q.ya+dy[g].min())-2,0)); y1=int(min(np.ceil(q.ya+dy[g].max())+3,NX))
    if x1<=x0 or y1<=y0: return None
    ny,nx=y1-y0,x1-x0; yy,xx=np.mgrid[y0:y1,x0:x1]; idx=(yy*NX+xx).ravel(); py=yy.ravel(); px=xx.ravel()
    # own model and unit-flux model on the box (entries outside the box are dropped)
    ey,ex=np.divmod(ii,NX); inb=(ex>=x0)&(ex<x1)&(ey>=y0)&(ey<y1); loc=(ey[inb]-y0)*nx+(ex[inb]-x0)
    own=np.bincount(loc,weights=(vv_*xe)[inb],minlength=ny*nx); Uf=np.bincount(loc,weights=vv_[inb],minlength=ny*nx)
    data=U["data"][idx]; model=U["model"][idx]; good=U["good"][idx]; w=U["w"][idx]
    decon=data-U["bkg"]-(model-own-U["bkg"]); wp=np.where(good,w,0.0)
    if STACK.startswith("nw"): K=float(STACK[2:]) if len(STACK)>2 else NEIGH_K; Nn=np.clip(model-own-U["bkg"],0,None); sig=np.where(wp>0,1/np.sqrt(np.maximum(wp,1e-30)),np.inf); wp=wp/(1+(Nn/sig/K)**2)
    lam=np.interp(py-(q.ya-1),dy[o_],wlg[o_],left=np.nan,right=np.nan); tx=(q.xa-1)+np.interp(lam,wlg,dx); offs=np.round(px-tx).astype(int); b=np.digitize(lam,edges)-1
    sel=(np.abs(offs)<=HW)&(b>=0)&(b<nb)&np.isfinite(lam)&(wp>0)
    def rect(v,var=False):
        acc=np.zeros((nb,2*HW+1)); cnt=np.zeros((nb,2*HW+1)); np.add.at(acc,(b[sel],offs[sel]+HW),v[sel]); np.add.at(cnt,(b[sel],offs[sel]+HW),1)
        return np.where(cnt>0,acc/np.maximum(cnt,1)**(2 if var else 1),np.nan)   # a cell is the MEAN of cnt pixels (~4 along the dispersion): its variance is the mean variance / cnt
    D2=rect(decon); M2=rect(own); V2=rect(1/np.maximum(wp,1e-30),var=True); U2=rect(Uf); R2=rect(data-U["bkg"]); C2=rect(model-own-U["bkg"])
    # per-unit matched-filter 1D on the box (columns of this source)
    wpl=wp[loc]; den=np.bincount(ce[inb],weights=wpl*vv_[inb]*Uf[loc],minlength=len(U["mcol"])); num=np.bincount(ce[inb],weights=wpl*vv_[inb]*decon[loc],minlength=len(U["mcol"])); vv=np.bincount(ce[inb],weights=wpl*vv_[inb]**2,minlength=len(U["mcol"]))
    F=np.full(nb,np.nan); V=np.full(nb,np.nan)
    for k in np.unique(ce):
        if den[k]>0 and vv[k]>0: F[int(U["bincol"][k])]=num[k]/den[k]*SCALE; V[int(U["bincol"][k])]=vv[k]/den[k]**2*SCALE**2
    s1=np.asarray(U["spec"][str(m)],float); e1=np.asarray(U["err"][str(m)],float)
    return dict(D2=D2,M2=M2,V2=V2,U2=U2,R2=R2,C2=C2,F=F,V=V,s1=s1,e1=e1)
def main(out,dirs,ids=None):
    """units are processed ONE AT A TIME (a unit's arrays are ~7 GB in memory); per-source results are kept, the unit freed"""
    per={}   # cat -> list of (tag, rect dict)
    meta={}; wl=None
    for d in dirs:
        U=unit_arrays(d); wl=U["wl"]
        cats=sorted(U["m_of_cat"]) if ids is None else [c for c in ids if c in U["m_of_cat"]]
        for cat in cats:
            r=rectify(U,cat)
            if r is None: continue
            per.setdefault(cat,[]).append((U["tag"],r))
            if cat not in meta:
                q=U["Wsrc"][U["Wsrc"].catalog_index==cat].iloc[0]; meta[cat]=dict(mag=float(q.mag),z_true=float(q.z_obs),re=float(q.re),star=bool(q.star))
        print(f"  {U['tag']}: {len(cats)} sources ({len(per)} total so far)",flush=True); del U
    nb=len(wl); res=[]; S2=[]; M2=[]; U2L=[]; VAR2=[]; NU=[]; FS=[]; ES=[]; FJ=[]; EJ=[]; FB=[]; EB=[]; FO=[]; EO=[]; PERU=[]; RAW=[]; CON=[]; HWES=[]
    for cat in sorted(per):
        R=per[cat]
        D=np.array([r["D2"] for _,r in R]); Mo=np.array([r["M2"] for _,r in R]); V2=np.array([r["V2"] for _,r in R]); F=np.array([r["F"] for _,r in R]); V=np.array([r["V"] for _,r in R]); s1=np.array([r["s1"] for _,r in R]); e1=np.array([r["e1"] for _,r in R])
        w2=np.where(np.isfinite(V2)&(V2>0),1/V2,0.0)
        if STACK=="median": comb=lambda A: np.nanmedian(A,0)
        else: comb=lambda A: np.where(w2.sum(0)>0,np.nansum(np.where(w2>0,A,0)*w2,0)/np.maximum(w2.sum(0),1e-300),np.nan)
        iv=np.where(np.isfinite(V)&(V>0),1/V,0.0)
        if STACK=="median": fst=np.nanmedian(F,0); est=np.where(iv.sum(0)>0,1.25/np.sqrt(np.maximum(iv.sum(0),1e-300)),np.nan)
        else: fst=np.where(iv.sum(0)>0,np.nansum(np.where(iv>0,F,0)*iv,0)/np.maximum(iv.sum(0),1e-300),np.nan); est=np.where(iv.sum(0)>0,1.25/np.sqrt(np.maximum(iv.sum(0),1e-300)),np.nan)
        ivj=np.where(np.isfinite(e1)&(e1>0),1/e1**2,0.0); fj=np.where(ivj.sum(0)>0,np.nansum(np.where(ivj>0,s1,0)*ivj,0)/np.maximum(ivj.sum(0),1e-300),np.nan); ej=np.where(ivj.sum(0)>0,1/np.sqrt(np.maximum(ivj.sum(0),1e-300)),np.nan)
        Uu=np.array([r["U2"] for _,r in R]); D2s=comb(D); U2s=comb(Uu); nun=np.isfinite(D).sum(0); RAW.append(comb(np.array([r["R2"] for _,r in R]))); CON.append(comb(np.array([r["C2"] for _,r in R])))
        var2=np.where(w2.sum(0)>0,(1.57 if STACK=="median" else 1.0)/np.maximum(w2.sum(0),1e-300),np.nan)   # per-cell variance of the stack (median: pi/2 penalty)
        # 1D directly from the stacked 2D (no joint fit): boxcar over |x|<=HWE, and profile-weighted (profile = stacked unit-flux model)
        # extraction half-width from the source size, applied to BOTH extractions
        # extraction half-width from the stacked unit-flux profile itself (Gaussian sigma of the cross-dispersion profile, which
        # includes PSF, orientation and the dispersion-direction mixing): +-2 sigma, clipped to HWE_MIN..HW (2026-12-06; the
        # r_e-based rule was too wide: r_e is along the major axis)
        pm=np.nansum(np.where(np.isfinite(U2s),U2s,0),0); xs_=np.arange(-HW,HW+1)
        try:
            from scipy.optimize import curve_fit
            pg,_=curve_fit(lambda x,A,mu,sg,c:A*np.exp(-0.5*((x-mu)/sg)**2)+c,xs_,pm,p0=[pm.max(),0,1.5,0]); sgm=abs(pg[2])
        except Exception: sgm=1.5
        hwe=int(np.clip(np.ceil(2*sgm),HWE_MIN,HW)); HWES.append(hwe)
        xs=np.arange(-HW,HW+1); box=np.abs(xs)<=hwe; ok=np.isfinite(D2s)&np.isfinite(U2s)&np.isfinite(var2)&(var2>0)&box[None,:]
        Db=np.where(ok&box[None,:],D2s,0.0); Ub=np.where(ok&box[None,:],U2s,0.0); Vb=np.where(ok&box[None,:],var2,0.0)
        fbox=np.where(Ub.sum(1)>0,Db.sum(1)/np.maximum(Ub.sum(1),1e-300)*SCALE,np.nan); ebox=np.where(Ub.sum(1)>0,np.sqrt(Vb.sum(1))/np.maximum(Ub.sum(1),1e-300)*SCALE,np.nan)
        P=np.where(ok,np.clip(U2s,0,None),0.0); wgt=np.where(ok,P/np.maximum(var2,1e-300),0.0); den=(wgt*np.where(ok,U2s,0)).sum(1)
        fopt=np.where(den>0,(wgt*np.where(ok,D2s,0)).sum(1)/np.maximum(den,1e-300)*SCALE,np.nan); eopt=np.where(den>0,np.sqrt((wgt**2*np.where(ok,var2,0)).sum(1))/np.maximum(den,1e-300)*SCALE,np.nan)
        S2.append(D2s); M2.append(comb(Mo)); U2L.append(U2s); VAR2.append(var2); NU.append(nun); FS.append(fst); ES.append(est); FJ.append(fj); EJ.append(ej); FB.append(fbox); EB.append(ebox); FO.append(fopt); EO.append(eopt); PERU.append([t for t,_ in R])
        res.append(dict(catalog_index=int(cat),**meta[cat],n_units=len(R),units=",".join(t for t,_ in R),snr_stack=float(np.nanmedian(fst/est)),snr_joint=float(np.nanmedian(fj/ej)),snr_opt=float(np.nanmedian(fopt/eopt)),snr_box=float(np.nanmedian(fbox/ebox)),hwe=hwe))
    T=pd.DataFrame(res); T.to_parquet(out.replace(".npz","_summary.parquet"),index=False)
    np.savez_compressed(out,catalog_index=np.array([r["catalog_index"] for r in res]),wl_um=wl,stack2d=np.array(S2,np.float32),model2d=np.array(M2,np.float32),nunit=np.array(NU,np.int8),flux_stack=np.array(FS,np.float32),err_stack=np.array(ES,np.float32),
                        flux_joint=np.array(FJ,np.float32),err_joint=np.array(EJ,np.float32),unit2d=np.array(U2L,np.float32),var2d=np.array(VAR2,np.float32),raw2d=np.array(RAW,np.float32),contam2d=np.array(CON,np.float32),
                        flux_box=np.array(FB,np.float32),err_box=np.array(EB,np.float32),flux_opt=np.array(FO,np.float32),err_opt=np.array(EO,np.float32),hwe=np.array(HWES,np.int8),units=np.array([",".join(p) for p in PERU]),stack=STACK)
    print(f"{len(res)} sources stacked over {len(dirs)} units ({STACK}) -> {out}"); print(T.sort_values("mag").head(10).to_string(index=False))
if __name__=="__main__":
    ids=[int(v) for v in os.environ["IDS"].split(",")] if os.environ.get("IDS") else None; main(sys.argv[1],sys.argv[2:],ids)
