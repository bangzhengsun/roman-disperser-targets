"""Targets mode, steps 7+8: per-target products from the window joint solve.

From targets_out/<id>/{joint.npz, models.npz, bases_<unit>.npz}: for every window, decontaminate (data − other sources'
model − background), rectify along the target's order-1 trace, and combine over units with the chosen method
(STACK=ivar | median | nw[K]); plus the joint-solve 1-D spectrum with its per-bin error, a stack-based 1-D
(matched filter) with its error, the contamination metric and flag, and a Data/Decontaminated/Model/Residual/1D figure.
    python targets_products.py targets_test_windows.parquet m205 [m762 ...]
Writes targets_out/<id>/product.npz, product.png and appends to targets_out/summary.parquet.
"""
import os, sys, json, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import jax; jax.config.update("jax_enable_x64", True)
from rdt import geometry as G, zfit, bases_io
NX=4088; SCALE=1e-17; HW=12; DLAM=44.0
STACK=os.environ.get("STACK","ivar"); NEIGH_K=float(os.environ.get("NEIGH_K","3")); CONT_C=float(os.environ.get("CONT_C","1.0")); DOM_C=float(os.environ.get("DOM_C","0.5"))
def draw_figure(d,tid,wl,s1,e1,raw2,con2,dec2,mod2,rs,mag,star,nu,contamination,flag,zr):
    # figure: two rows per source. (a) Data (b) Model of contaminants (c) Decontaminated / (d) Joint-fit model (e) Residual (f) 1D
    FT=17; FL=13; plt.rcParams.update({"font.size":FL})
    fig,axs=plt.subplots(2,3,figsize=(22,9)); axs=axs.ravel(); ext=[wl[0],wl[-1],-HW,HW]
    v=max(np.nanpercentile(dec2,99.7),0.3); vr=max(np.nanpercentile(raw2,99.7),0.3)
    lo2=float(os.environ.get("VMIN2D","-0.2"))   # slightly above zero-noise so the sky background renders near white
    panels=[(raw2,lo2,vr,f"(a) {tid}: Data"),(con2,lo2,vr,"(b) Model of contaminants"),(dec2,lo2,v,"(c) Decontaminated 2D spectrum"),(mod2,lo2,v,"(d) Joint-fit model"),(dec2-mod2,-rs,rs,"(e) Residual")]
    for a,(im,lo,hi,title) in zip(axs[:5],panels):
        a.imshow(im.T,origin="lower",aspect="auto",cmap="gray_r",extent=ext,vmin=lo,vmax=hi); a.set_title(title,fontsize=FT,loc="left"); a.set_xlabel("λ (µm)",fontsize=FL); a.set_ylabel("cross-dispersion (px)",fontsize=FL); a.tick_params(labelsize=FL-1)
    ax=axs[5]; ax.fill_between(wl,s1-e1,s1+e1,color="k",alpha=.15,label="±1σ"); ax.plot(wl,s1,"k-",lw=1.2,label="joint fit"); top=np.nanmax(s1[6:-6])*1.35; ax.set_ylim(min(0,np.nanpercentile(s1,1)*1.2),top if np.isfinite(top) and top>0 else 1)
    ax.set_title("(f) 1D spectrum",fontsize=FT,loc="left"); ax.text(0.02,0.95,f"mag {mag:.2f}, {'star' if star else 'galaxy'} (L4), {nu} windows\ncontamination {contamination:.2f}, {flag}",transform=ax.transAxes,ha="left",va="top",fontsize=FL); ax.set_ylabel("f_λ (erg s⁻¹ cm⁻² Å⁻¹)",fontsize=FL); ax.set_xlabel("λ (µm)",fontsize=FL); ax.tick_params(labelsize=FL-1); ax.legend(fontsize=FL-1,loc="center left")
    if zr and zr["quality"]!="none":
        for name,vv in zr.get("lines_all",{}).items():
            if vv["flux"]>3*vv["err"] and wl[0]<vv["wl_um"]<wl[-1]:
                ax.axvline(vv["wl_um"],color="C3",lw=1,alpha=.7); ax.text(vv["wl_um"],top*0.72,{"Ha+NII":"Hα","Hb":"Hβ","OIII":"[OIII]","OII":"[OII]","SII":"[SII]"}.get(name,name),color="C3",fontsize=FL+1,rotation=90,va="top",ha="right")
        ax.text(0.98,0.95,f"z = {zr['z']:.4f}",transform=ax.transAxes,ha="right",va="top",fontsize=FT+5,color="C3",fontweight="bold")
        ax.text(0.98,0.80,f"{zr['n_lines_3sig']} lines, {zr['quality']}",transform=ax.transAxes,ha="right",va="top",fontsize=FL,color="C3")
    else: ax.text(0.98,0.95,"no redshift",transform=ax.transAxes,ha="right",va="top",fontsize=FT+5,color="C3",fontweight="bold")
    plt.tight_layout(); plt.savefig(f"{d}/product.png",dpi=80); plt.close(fig)
def redraw(d,tid):
    """figure only, from product.npz (window bases already deleted)"""
    P=np.load(f"{d}/product.npz"); row=json.loads(str(P["meta"])); zf=f"{d}/redshift.json"; zr=json.load(open(zf)) if os.path.exists(zf) else None
    dec2=P["decon2d"].astype(float); mod2=P["model2d"].astype(float); rs=max(0.3,4*float(np.nanstd((dec2-mod2)[np.abs(dec2-mod2)<np.nanpercentile(np.abs(dec2-mod2),90)])))
    draw_figure(d,tid,P["wl_um"],P["flux"].astype(float),P["err"].astype(float),P["raw2d"].astype(float),P["contam2d"].astype(float),dec2,mod2,rs,row["mag_l4"],bool(row["star"]),int(row["n_windows"]),float(row["contamination"]),row["flag"],zr)
    return row
def product(windows,tid,be):
    d=os.environ.get("TOUT","targets_out")+f"/{tid}"; J=np.load(f"{d}/joint.npz",allow_pickle=True); M=np.load(f"{d}/models.npz",allow_pickle=True)
    if not glob.glob(f"{d}/bases_*.npz") and os.path.exists(f"{d}/product.npz") and "contam2d" in np.load(f"{d}/product.npz").files: return redraw(d,tid)
    MS=pd.DataFrame.from_records(J["sources"]); wl=J["wl_c"]; nb=len(wl); x=J["x"]; off=J["off"]; bins=M["bins"]; tags=list(J["units"]); spec=J["spec_free"].item(); err=J["err_free"].item()
    tm=int(np.flatnonzero(MS.is_target.values)[0]); s1=np.asarray(spec[str(tm)],float); e1=np.asarray(err[str(tm)],float)
    W=pd.read_parquet(windows); W=W[(W.id==tid)&(W.target_src>=0)].set_index("unit")
    edges=wl[0]-DLAM/2e4+np.arange(nb+1)*DLAM/1e4; nu=len(tags)
    R2=np.full((nu,nb,2*HW+1),np.nan); D2=R2.copy(); C2=R2.copy(); U2=R2.copy(); V2=R2.copy(); MOD2=R2.copy(); F=np.full((nu,nb),np.nan); V=np.full((nu,nb),np.nan); cont=0.0; own_tot=0.0; dom={}
    for ui,t in enumerate(tags):
        r=W.loc[t]; x0,y0,x1,y1=[int(v) for v in M[f"canvas_{t}"]]; ny,nx=y1-y0,x1-x0
        data=np.asarray(M[f"data_{t}"],float); model=np.asarray(M[f"model_{t}"],float); good=np.asarray(M[f"good_{t}"]); w=np.asarray(M[f"w_{t}"],float)
        Z=bases_io.load(f"{d}/bases_{t}.npz"); umap=dict(zip(M[f"umap_src_{t}"].tolist(),M[f"umap_m_{t}"].tolist()))
        # per-column master index and unknown index; own model (target), unit-flux own (U) and per-neighbour models
        mcol=np.array([umap.get(int(v),-1) for v in Z["src"]]); ucol=np.full(len(mcol),-1,np.int64)
        for m in np.unique(mcol[mcol>=0]):
            sel=np.flatnonzero(mcol==m); ks=bins[off[m]:off[m+1]]; pos=np.searchsorted(ks,Z["bin"][sel]); ok=(pos<len(ks))&(ks[np.minimum(pos,len(ks)-1)]==Z["bin"][sel]); ucol[sel[ok]]=off[m]+pos[ok]
        cole=bases_io.col_of_entry(Z); fi=Z["idx_flat"]; fv=Z["val_flat"].astype(float)*SCALE; valid=ucol[cole]>=0
        xe=np.where(valid,x[np.maximum(ucol[cole],0)],0.0); me=mcol[cole]
        own=np.bincount(fi[valid&(me==tm)],weights=(fv*xe)[valid&(me==tm)],minlength=ny*nx); U=np.bincount(fi[me==tm],weights=fv[me==tm],minlength=ny*nx)
        others={}
        for m in np.unique(me[valid&(me>=0)&(me!=tm)]):
            e=valid&(me==m); others[int(m)]=np.bincount(fi[e],weights=(fv*xe)[e],minlength=ny*nx)
        okm=np.isfinite(model); lo=own<=np.percentile(own,20); bkg=np.nanmedian(model[okm&lo]) if (okm&lo).any() else np.nan
        if not np.isfinite(bkg): bkg=np.nanmedian(model[okm])
        decon=data-(model-own); raw=data-bkg; resid=data-model
        fp=np.isfinite(own)&(own>0); own_tot+=np.nansum(own[fp]**2)
        for m,o in others.items(): c=np.nansum(own[fp]*np.clip(o[fp],0,None)); cont+=c; dom[m]=dom.get(m,0.0)+c
        fixed_other=np.clip(np.nan_to_num(model-own-sum(others.values(),np.zeros(ny*nx))-bkg),0,None); cont+=np.nansum(own[fp]*fixed_other[fp])
        # weights for the stack
        wp=np.where(good&(w>0),w,0.0); wp=np.where(wp>0,1/np.maximum(np.asarray(M[f"w_{t}"],float),1e-30),0.0)   # placeholder, replaced below by 1/err^2 from w (w = 1/(err^2+modelerr^2))
        wp=np.where(good,np.asarray(M[f"w_{t}"],float),0.0)
        if STACK.startswith("nw"):
            K=float(STACK[2:]) if len(STACK)>2 else NEIGH_K; Nn=np.clip(model-own-bkg,0,None); sig=np.where(wp>0,1/np.sqrt(np.maximum(wp,1e-30)),np.inf); wp=wp/(1.0+(Nn/sig/K)**2)
        # rectify along the target's trace in this unit
        Wsrc=pd.read_parquet(os.environ.get("WINPREFIX","targets_win")+f"_{tid}_{t}.parquet"); q=Wsrc.loc[int(r.target_src)]
        ch=G.Chain(be,int(r.sca),(10.0,0.0,float(r.roll)),order="1"); wlg=np.linspace(1.0,1.93,400); dx,dy=ch.shifts(float(q.xa),float(q.ya),wlg); o_=np.argsort(dy)
        py,px=np.divmod(np.arange(ny*nx),nx); py=py+y0; px=px+x0
        lam=np.interp(py-(q.ya-1),dy[o_],wlg[o_],left=np.nan,right=np.nan); tx=(q.xa-1)+np.interp(lam,wlg,dx); offs=np.round(px-tx).astype(int); b=np.digitize(lam,edges)-1
        sel=(np.abs(offs)<=HW)&(b>=0)&(b<nb)&np.isfinite(lam)&(wp>0)
        def rect(v):
            acc=np.zeros((nb,2*HW+1)); cnt=np.zeros((nb,2*HW+1)); np.add.at(acc,(b[sel],offs[sel]+HW),v[sel]); np.add.at(cnt,(b[sel],offs[sel]+HW),1); return np.where(cnt>0,acc/np.maximum(cnt,1),np.nan)
        R2[ui]=rect(raw); D2[ui]=rect(decon); C2[ui]=rect(model-own-bkg); U2[ui]=rect(U); MOD2[ui]=rect(own); V2[ui]=rect(1/np.maximum(wp,1e-30))
        # matched-filter 1-D per unit on the decontaminated pixels (as r5_stack), vectorised over the target's columns
        te=(me==tm); ce=cole[te]; vv_=fv[te]; ii=fi[te]
        den=np.bincount(ce,weights=wp[ii]*vv_*U[ii],minlength=len(mcol)); num=np.bincount(ce,weights=wp[ii]*vv_*decon[ii],minlength=len(mcol)); vv=np.bincount(ce,weights=wp[ii]*vv_*vv_,minlength=len(mcol))
        for k in np.flatnonzero(mcol==tm):
            if den[k]>0 and vv[k]>0: F[ui,int(Z["bin"][k])]=num[k]/den[k]*SCALE; V[ui,int(Z["bin"][k])]=vv[k]/den[k]**2*SCALE**2
    # combine
    iv=np.where(np.isfinite(V)&(V>0),1/V,0.0); fst=np.where(iv.sum(0)>0,np.nansum(np.where(iv>0,F,0)*iv,0)/np.maximum(iv.sum(0),1e-300),np.nan); est=np.where(iv.sum(0)>0,1.25/np.sqrt(np.maximum(iv.sum(0),1e-300)),np.nan)
    w2=np.where(np.isfinite(V2)&(V2>0),1/V2,0.0)
    if STACK=="median": comb=lambda A: np.nanmedian(A,0)
    else: comb=lambda A: np.where(w2.sum(0)>0,np.nansum(np.where(w2>0,A,0)*w2,0)/np.maximum(w2.sum(0),1e-300),np.nan)
    raw2,dec2,mod2,con2=comb(R2),comb(D2),comb(MOD2),comb(C2); nun=np.isfinite(D2).sum(0); sig2=np.where(w2.sum(0)>0,1/np.sqrt(np.maximum(w2.sum(0),1e-300)),np.nan); rs=max(0.3,4*float(np.nanmedian(sig2)))
    contamination=cont/max(own_tot,1e-30); dshare=(max(dom.values())/max(own_tot,1e-30)) if dom else 0.0; dneigh=max(dom,key=dom.get) if dom else -1
    flag="contaminated" if (contamination>CONT_C or dshare>DOM_C) else "clean"
    zf=f"{d}/redshift.json"; zr=json.load(open(zf)) if os.path.exists(zf) else None
    q0=MS.loc[tm]; row=dict(id=tid,ra=q0.ra,dec=q0.dec,mag_l4=q0.mag,r50=q0.fluxfrac_radius_50,star=bool(q0.star),n_windows=nu,units=",".join(tags),n_bins=int(np.isfinite(s1).sum()),
        snr_median=float(np.nanmedian(s1/e1)),contamination=float(contamination),dom_share=float(dshare),dom_neighbour_mag=float(MS.loc[dneigh].mag) if dneigh>=0 else np.nan,flag=flag,stack=STACK,
        z=zr["z"] if zr else np.nan,z_dchi2=zr["dchi2"] if zr else np.nan,z_hyp=zr["hyp"] if zr else "",z_quality=zr["quality"] if zr else "",z_nlines=zr["n_lines_3sig"] if zr else 0,
        line_flux=(zr["lines"].get("Ha+NII",zr["lines"].get("OIII",np.nan)) if zr else np.nan))
    np.savez_compressed(f"{d}/product.npz",wl_um=wl,flux=s1.astype(np.float32),err=e1.astype(np.float32),flux_stack=fst.astype(np.float32),err_stack=est.astype(np.float32),
        raw2d=raw2.astype(np.float32),contam2d=con2.astype(np.float32),decon2d=dec2.astype(np.float32),model2d=mod2.astype(np.float32),nunit=nun.astype(np.int8),units=np.array(tags),meta=json.dumps(row))
    draw_figure(d,tid,wl,s1,e1,raw2,con2,dec2,mod2,rs,q0.mag,bool(q0.star),nu,contamination,flag,zr)

    return row
def main(windows,ids):
    be=G.V08Backend(); rows=[product(windows,t,be) for t in ids]; T=pd.DataFrame(rows)
    f=os.environ.get("TOUT","targets_out")+"/summary.parquet"
    if os.path.exists(f): old=pd.read_parquet(f); T=pd.concat([old[~old.id.isin(T.id)],T],ignore_index=True)
    T.to_parquet(f,index=False); print(T.to_string(index=False))
if __name__=="__main__": main(sys.argv[1],sys.argv[2:])
