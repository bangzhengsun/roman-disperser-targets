"""Six-panel figure per source from a multi-roll stack (same layout as the single-source products):
(a) Data (b) Model of contaminants (c) Decontaminated 2D spectrum (d) Joint-fit model (e) Residual (f) 1D collapsed ± 1σ
with the measured redshift (chi2 scan) and the truth lines/z.
    python xmm_show_stack6.py <stack.npz> <z.csv> <cat> [...]  -> <dir>/present_<cat>.png
"""
from rdt import config
import os, sys, numpy as np, pandas as pd, zarr, pyarrow.parquet as pq
from rdt import zfit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
CATD=config.XMM_CATALOGS; HW=12; CONT_WIN=int(os.environ.get("CONT_WIN","15")); LINE_SN=float(os.environ.get("LINE_SN","2.0"))   # lines labelled when the matched-filter S/N at the adopted z exceeds this
NAMES={"Ha+NII":"Hα","Hb":"Hβ","OIII":"[OIII]","OII":"[OII]","SIII9531":"[SIII]","Pab":"Paβ","HeI":"HeI","Pag":"Paγ"}
def main(f,zcsv,cats):
    Z=np.load(f,allow_pickle=True); T=pd.read_parquet(f.replace(".npz","_summary.parquet")).set_index("catalog_index"); wl=Z["wl_um"]; ci=list(Z["catalog_index"]); ZC=pd.read_csv(zcsv).set_index("catalog_index")
    M=pq.read_table(f"{CATD}/metadata.parquet",columns=["hp_uniq","hp_row","type"]).to_pandas(); zs=zarr.open(f"{CATD}/seds.zarr",mode="r"); wlA=np.asarray(zs["wavelengths"]); edges=np.r_[wl[0]-0.0022,wl+0.0022]*1e4
    for cat in cats:
        cat=int(cat); k=ci.index(cat); q=T.loc[cat]; R2=Z["raw2d"][k].astype(float); C2=Z["contam2d"][k].astype(float); D2=Z["stack2d"][k].astype(float); M2=Z["model2d"][k].astype(float); fo=Z["flux_opt"][k].astype(float); eo=Z["err_opt"][k].astype(float)
        tb=None
        if M.type[cat]=="SER": sed=np.asarray(zs["galaxy_seds"][f"hp_{int(M.hp_uniq[cat])}"][int(M.hp_row[cat])],float); tb=np.array([np.mean(sed[(wlA>=edges[i])&(wlA<edges[i+1])]) for i in range(len(wl))])
        zc=ZC.loc[cat]
        # redshift and line labels from the ADOPTED method (Euclid port, zeuclid.measure); the chi2 scan only as fallback
        from rdt import zeuclid as ZE
        hy_=float(np.clip(np.ceil(3*float(q.re)/0.11),6,20)); m_=ZE.measure(wl*1e4,fo,eo,(2*hy_/4)/2/2.45); zbest=m_["z_rule"] if m_["z_rule"] is not None else m_["z"]
        fnu_=fo*(wl*1e4)**2/ZE.C_AA*1e29; efnu_=eo*(wl*1e4)**2/ZE.C_AA*1e29; Zr_=ZE.redshift(wl*1e4,fnu_-ZE.continuum(wl*1e4,fnu_,efnu_),efnu_,(2*hy_/4)/2/2.45)
        EN={"Halpha":"Hα","Hbeta":"Hβ","[OIII]5007":"[OIII]","[OIII]4959":"","[OII]3727":"[OII]","[SII]6724":"[SII]","[SIII]9531":"[SIII]","[SIII]9069":"[SIII]","Pabeta":"Paβ","Pagamma":"Paγ","HeI10830":"HeI","Hgamma":"Hγ","[NII]6584":"","[FeII]12570":"[FeII]","[FeII]16440":"[FeII]","Paalpha":"Paα"}
        if zbest is not None:
            lines_all={}
            for ln,(l0,wt) in ZE.LINES.items():
                lz=l0*(1+zbest)
                if ZE.BAND[0]<lz<ZE.BAND[1]: j=int(np.argmin(np.abs(wl*1e4-lz))); sn=float(Zr_["SNn"][j]); lines_all[ln]=dict(flux=sn,err=1.0,wl_um=lz/1e4)
            r=dict(z=float(zbest),lines_all=lines_all,n_lines_3sig=m_["n_lines_sn3"])
        else: r=dict(z=np.nan,lines_all={},n_lines_3sig=0)
        ZOVER={int(t.split(":")[0]):(float(t.split(":")[1]),t.split(":")[2]) for t in os.environ.get("ZOVER","").split(",") if t}   # cat:z:line -> show this (wrong) solution instead
        if cat in ZOVER:
            zo,ln=ZOVER[cat]; rest={"Ha":6563,"OIII":5007,"OII":3727,"SIII9531":9531}; r=dict(z=zo,lines_all={ln+"+NII" if ln=="Ha" else ln:dict(flux=1.0,err=0.0,wl_um=rest[ln]*(1+zo)/1e4)},n_lines_3sig=1)
        # emission-line map: stacked decontaminated 2D minus a 2D continuum model = line-clipped running-median continuum of the
        # collapsed 1D (f_lambda) x the stacked unit-flux profile (the same quantity the 1D was divided by)
        from scipy.ndimage import median_filter, uniform_filter1d
        U2=Z["unit2d"][k].astype(float); V2=Z["var2d"][k].astype(float)
        def runmed(y,e,win=CONT_WIN):
            """line-clipped running median: 3 iterations, positive outliers > 2.5 sigma and their +-1 neighbours masked, then 5-bin smoothing"""
            ok=np.isfinite(y); c=np.where(ok,y,np.nan); keep=ok.copy()
            for _ in range(3):
                yy=np.where(keep,y,np.nan); idx=np.flatnonzero(np.isfinite(yy)); c=np.full_like(y,np.nan); c[idx]=median_filter(yy[idx],size=win,mode="nearest"); c=np.interp(np.arange(len(y)),idx,c[idx]) if len(idx) else c
                hi=ok&((y-c)>2.5*e); hi=hi|np.r_[hi[1:],False]|np.r_[False,hi[:-1]]; keep=ok&~hi
            return np.where(ok,uniform_filter1d(c,5,mode="nearest"),np.nan)
        cont=runmed(fo,eo)
        C2=U2*(cont/1e-17)[:,None]; L2=D2-C2
        FT=17; FL=13; plt.rcParams.update({"font.size":FL}); fig=plt.figure(figsize=(22,9)); gs=fig.add_gridspec(2,3); ext=[wl[0],wl[-1],-HW,HW]
        # stretch: vmax at the 99.9 percentile of the decontaminated stack, at least 2.5x its noise (faint sources were nearly invisible at 99.7 %)
        sig2=float(np.nanmedian(np.sqrt(np.nan_to_num(Z["var2d"][k].astype(float),nan=np.inf)))); v=max(np.nanpercentile(D2,99.9)*0.5,5*sig2); vr=max(np.nanpercentile(R2,99.9)*0.5,5*sig2); lo2=-1.5*sig2
        panels=[(R2,lo2,vr,f"(a) {cat}: Data ({q.n_units} exposures, median)",gs[0,0]),(D2,lo2,v,"(b) Decontaminated 2D spectrum",gs[0,1]),(L2,lo2,v,"(c) Emission-line map",gs[0,2])]
        hwe=int(Z["hwe"][k]) if np.ndim(Z["hwe"]) else int(Z["hwe"])
        for im,lo,hi,t,g in panels:
            a=fig.add_subplot(g); a.imshow(im.T,origin="lower",aspect="auto",cmap="gray_r",extent=ext,vmin=lo,vmax=hi); a.set_title(t,fontsize=FT,loc="left"); a.set_xlabel("λ (µm)"); a.set_ylabel("cross-dispersion (px)")
            if t.startswith("(c)"):
                for yv in (-hwe-0.5,hwe+0.5): a.axhline(np.clip(yv,-HW+0.3,HW-0.3),color="C3",ls="--",lw=1.2)   # stays inside the panel when the aperture is the full width
        hwe=int(Z["hwe"][k]) if np.ndim(Z["hwe"]) else int(Z["hwe"]); okm=np.isfinite(L2)&np.isfinite(U2)&np.isfinite(V2)&(V2>0)&(np.abs(np.arange(-HW,HW+1))<=hwe)[None,:]; P=np.where(okm,np.clip(U2,0,None),0.0); wgt=np.where(okm,P/np.maximum(V2,1e-300),0.0); den=(wgt*np.where(okm,U2,0)).sum(1)
        fl=np.where(den>0,(wgt*np.where(okm,L2,0)).sum(1)/np.maximum(den,1e-300)*1e-17,np.nan); el=np.where(den>0,np.sqrt((wgt**2*np.where(okm,V2,0)).sum(1))/np.maximum(den,1e-300)*1e-17,np.nan)
        fl[:4]=np.nan; fl[-4:]=np.nan; el[:4]=np.nan; el[-4:]=np.nan   # edge bins (sensitivity → 0) are not shown
        ax=fig.add_subplot(gs[1,:]); ax.fill_between(wl,fl-el,fl+el,color="k",alpha=.15); ax.plot(wl,fl,"k-",lw=1.2,label="Extracted spectrum")
        if tb is not None: ax.plot(wl,tb-runmed(tb,np.full_like(tb,1e-30)),"C3-",lw=1.0,alpha=.8,label="Truth SED")
        top=np.nanmax(fl[6:-6])*1.35; bot=max(np.nanpercentile(fl[6:-6]-el[6:-6],2),-0.35*top); ax.set_ylim(bot,top); ax.set_title("(d) 1D emission-line spectrum",fontsize=FT,loc="left"); ax.set_xlabel("λ (µm)"); ax.set_ylabel("f_λ (erg s⁻¹ cm⁻² Å⁻¹)"); ax.legend(fontsize=FL,loc="upper left")
        for n,vv in r["lines_all"].items():
            if vv["flux"]>LINE_SN and wl[0]<vv["wl_um"]<wl[-1] and EN.get(n,n)!="": ax.axvline(vv["wl_um"],color="C3",lw=1,alpha=.7); ax.text(vv["wl_um"],top*0.72,EN.get(n,n),color="C3",fontsize=FT+1,rotation=90,va="top",ha="right")
        ax.text(0.98,0.95,(f"z = {r['z']:.3f}" if np.isfinite(r['z']) else "no redshift"),transform=ax.transAxes,ha="right",va="top",fontsize=FT+5,color="C3",fontweight="bold"); ax.text(0.98,0.80,f"z_true = {q.z_true:.3f}",transform=ax.transAxes,ha="right",va="top",fontsize=FT+2,color="C3"); ax.text(0.98,0.67,(f"Δz/(1+z) = {(r['z']-q.z_true)/(1+q.z_true):+.4f}" if np.isfinite(r['z']) else ""),transform=ax.transAxes,ha="right",va="top",fontsize=FT,color="C3")
        plt.tight_layout(); o=os.path.join(os.path.dirname(f),f"present_{cat}.png"); plt.savefig(o,dpi=80); plt.close(fig); print("wrote",o)
if __name__=="__main__": main(sys.argv[1],sys.argv[2],sys.argv[3:])
