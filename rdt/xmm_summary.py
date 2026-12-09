"""Roman per-source summary figure (GELSA-style): header stats, exposure coverage, contaminants, 1D (per-exposure vs stack),
best/worst-exposure 2D (data/model/residual), final 1D with lines at the adopted z; page 2: 2D of every exposure.
Step 1 (slow, per unit): python xmm_summary.py collect <cat> <stack.npz> [<stack_z.csv>]   -> xmm_out/summary_<cat>.npz
Step 2:                    python xmm_summary.py draw <cat>                                 -> xmm_out/summary_<cat>_p1.png, _p2.png
"""
import os, sys, json, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from rdt import zeuclid as ZE
HW=12; NX=4088
def collect(cat,stackf,zcsv):
    from rdt import xmm_stack as XS
    T=pd.read_parquet(stackf.replace(".npz","_summary.parquet")).set_index("catalog_index"); q=T.loc[cat]; units=q.units.split(","); Z=np.load(stackf,allow_pickle=True); k=list(Z["catalog_index"]).index(cat)
    per=[]; W0=None
    for t in units:
        d=f"xmm_out/{t}"; U=XS.unit_arrays(d); r=XS.rectify(U,cat)
        if r is None: del U; continue
        Wsrc=U["Wsrc"]; me=Wsrc[Wsrc.catalog_index==cat].iloc[0]
        # exposure footprint on the sky = bounding quadrilateral of the on-SCA sources (approximation of the SCA outline)
        on=Wsrc[Wsrc.on_sca] if "on_sca" in Wsrc.columns else Wsrc; ra,dec=on.ra.values,on.dec.values
        hull=[(ra.min(),dec.min()),(ra.max(),dec.min()),(ra.max(),dec.max()),(ra.min(),dec.max())]
        pts=np.c_[ra,dec]; 
        try:
            from scipy.spatial import ConvexHull; h=ConvexHull(pts); hull=pts[h.vertices].tolist()
        except Exception: pass
        # contaminants: sources whose order-1 trace band overlaps the target's within +-HW px across (same unit frame)
        dx=Wsrc.xa.values-float(me.xa); near=Wsrc[(np.abs(dx)<=HW+6)&(Wsrc.index!=me.name)&(Wsrc.mag<float(me.mag)+4)]
        V2=r["V2"]; chi=float(np.nanmean(((r["D2"]-r["M2"])**2/V2)[np.isfinite(V2)&(V2>0)]))
        per.append(dict(unit=t,R2=r["R2"],D2=r["D2"],M2=r["M2"],C2=r["C2"],V2=r["V2"],F=r["F"],V=r["V"],chi2=chi,npx=int(np.isfinite(r["D2"]).sum()),hull=hull,contam=near[["ra","dec","mag","catalog_index"]].values.tolist() if len(near) else []))
        if W0 is None: W0=dict(ra=float(me.ra),dec=float(me.dec),mag=float(me.mag),z_true=float(me.z_obs),re=float(me.re))
        print(f"  {t}: chi2/px {chi:.2f}, {len(near)} nearby traces",flush=True); del U
    ZC=pd.read_csv(zcsv).set_index("catalog_index") if zcsv else None
    np.savez_compressed(f"xmm_out/summary_{cat}.npz",cat=cat,units=[p["unit"] for p in per],R2=np.array([p["R2"] for p in per]),D2=np.array([p["D2"] for p in per]),M2=np.array([p["M2"] for p in per]),C2=np.array([p["C2"] for p in per]),V2=np.array([p["V2"] for p in per]),
        F=np.array([p["F"] for p in per]),V=np.array([p["V"] for p in per]),chi2=np.array([p["chi2"] for p in per]),npx=np.array([p["npx"] for p in per]),hulls=json.dumps([p["hull"] for p in per]),contam=json.dumps([p["contam"] for p in per]),meta=json.dumps(W0),
        wl=Z["wl_um"],stack2d=Z["stack2d"][k],model2d=Z["model2d"][k],unit2d=Z["unit2d"][k],var2d=Z["var2d"][k],flux_opt=Z["flux_opt"][k],err_opt=Z["err_opt"][k],hwe=int(Z["hwe"][k]),
        ze=float(ZC.loc[cat].ze_opt) if ZC is not None else np.nan,qe=str(ZC.loc[cat].qe_opt) if ZC is not None else "")
    print("wrote",f"xmm_out/summary_{cat}.npz")
def draw(cat):
    S=np.load(f"xmm_out/summary_{cat}.npz",allow_pickle=True); meta=json.loads(str(S["meta"])); units=list(S["units"]); n=len(units); wl=S["wl"]; wlA=wl*1e4
    hulls=json.loads(str(S["hulls"])); contam=json.loads(str(S["contam"])); chi2=S["chi2"]; D2=S["stack2d"].astype(float); U2=S["unit2d"].astype(float); V2s=S["var2d"].astype(float); fo=S["flux_opt"].astype(float); eo=S["err_opt"].astype(float); hwe=int(S["hwe"])
    # adopted redshift and lines (Euclid method on the collapsed spectrum)
    hy=float(np.clip(np.ceil(3*meta["re"]/0.11),6,20)); sg=(2*hy/4)/2/2.45; m=ZE.measure(wlA,fo,eo,sg); z=m["z_rule"] if m["z_rule"] is not None else m["z"]; q=m["quality"]
    fnu=fo*wlA**2/ZE.C_AA*1e29; efnu=eo*wlA**2/ZE.C_AA*1e29; cont=ZE.continuum(wlA,fnu,efnu); fl_nu=fnu-cont
    # line map and its collapsed 1D (as in the product figure)
    from scipy.ndimage import median_filter, uniform_filter1d
    def runmed(y,e,win=15):
        ok=np.isfinite(y); keep=ok.copy(); c=np.where(ok,y,np.nan)
        for _ in range(3):
            idx=np.flatnonzero(keep); cc=np.full_like(y,np.nan); cc[idx]=median_filter(y[idx],size=win,mode="nearest"); c=np.interp(np.arange(len(y)),idx,cc[idx]); hi=ok&((y-c)>2.5*e); hi=hi|np.r_[hi[1:],False]|np.r_[False,hi[:-1]]; keep=ok&~hi
        return np.where(ok,uniform_filter1d(c,5,mode="nearest"),np.nan)
    cl=runmed(fo,eo); L2=D2-U2*(cl/1e-17)[:,None]
    okm=np.isfinite(L2)&np.isfinite(U2)&np.isfinite(V2s)&(V2s>0)&(np.abs(np.arange(-HW,HW+1))<=hwe)[None,:]; P=np.where(okm,np.clip(U2,0,None),0.0); wgt=np.where(okm,P/np.maximum(V2s,1e-300),0.0); den=(wgt*np.where(okm,U2,0)).sum(1)
    fl=np.where(den>0,(wgt*np.where(okm,L2,0)).sum(1)/np.maximum(den,1e-300)*1e-17,np.nan); el=np.where(den>0,np.sqrt((wgt**2*np.where(okm,V2s,0)).sum(1))/np.maximum(den,1e-300)*1e-17,np.nan); fl[:4]=fl[-4:]=np.nan
    # contaminants: unique by catalog_index over units
    cd={}
    ref=units[0]; Wr=pd.read_parquet(f"targets_win_{ref}_{ref}.parquet"); me=Wr[Wr.catalog_index==cat].iloc[0]
    near=Wr[(np.abs(Wr.xa-me.xa)<=HW+6)&(np.abs(Wr.ya-me.ya)<=950)&(Wr.catalog_index!=cat)&(Wr.mag<float(me.mag)+4)]   # order-1 traces overlapping the target's trace band
    for _,r_ in near.iterrows(): cd[int(r_.catalog_index)]=(float(r_.ra),float(r_.dec),float(r_.mag))
    # ---------------- page 1
    FT=15; plt.rcParams.update({"font.size":11}); fig=plt.figure(figsize=(20,12.5)); gs=GridSpec(4,6,figure=fig,height_ratios=[0.55,2.2,0.05,1.9],hspace=0.55,wspace=0.45)
    fig.text(0.01,0.985,"Roman Disperser decontamination summary",fontsize=22,fontweight="bold",va="top")
    hdr=[("object_id",f"{cat}"),("redshift",f"{z:.3f}" if z is not None else "none"),("quality",q),("exposures",f"{n}"),("contaminants",f"{len(cd)}"),("χ²/N (mean)",f"{np.mean(chi2):.2f}"),("F158",f"{meta['mag']:.2f}"),("z_true",f"{meta['z_true']:.3f}")]
    for i,(k_,v_) in enumerate(hdr): x=0.06+i*0.118; fig.text(x,0.91,k_,fontsize=12,color="0.4"); fig.text(x,0.88,v_,fontsize=20,fontweight="bold")
    ax=fig.add_subplot(gs[1,0:2]); cosd=np.cos(np.radians(meta["dec"]))
    for h in hulls: h=np.array(h+[h[0]]); ax.fill(h[:,0],h[:,1],color="C0",alpha=0.06); ax.plot(h[:,0],h[:,1],color="C0",lw=0.5,alpha=0.6)
    ax.plot(meta["ra"],meta["dec"],"k*",ms=16); ax.set_xlabel("RA [deg]"); ax.set_ylabel("Dec [deg]"); ax.set_title(f"Exposure coverage ({n} exposures)",fontsize=FT,fontweight="bold"); ax.invert_xaxis(); ax.set_aspect(1/cosd); ax.grid(alpha=.3)
    ax=fig.add_subplot(gs[1,2]); ax.plot(0,0,"k*",ms=16)
    for ci,(ra,dec,mag) in cd.items():
        dra=(ra-meta["ra"])*cosd*3600; ddec=(dec-meta["dec"])*3600
        if abs(dra)<8 and abs(ddec)<8: ax.plot(dra,ddec,"o",color="C3",ms=max(2,12-(mag-18))); ax.text(dra,ddec+0.4,f"{mag:.1f}",fontsize=8,ha="center",color="C3")
    ax.set_xlim(8,-8); ax.set_ylim(-8,8); ax.set_aspect("equal"); ax.set_xlabel('ΔRA ["]'); ax.set_ylabel('ΔDec ["]'); ax.set_title("contaminants (within 8\")",fontsize=12,color="0.3"); ax.grid(alpha=.3)
    gs1=gs[1,3:6].subgridspec(2,1,height_ratios=[3,1],hspace=0.08); ax=fig.add_subplot(gs1[0]); F=S["F"].astype(float); V=S["V"].astype(float)
    fo=fo.copy(); fo[:4]=fo[-4:]=np.nan; F=F.copy(); F[:,:4]=F[:,-4:]=np.nan
    for i in range(n): ax.plot(wl,F[i],color="C0",lw=0.5,alpha=0.25)
    ax.fill_between(wl,fo-eo,fo+eo,color="0.6",alpha=.4); ax.plot(wl,fo,"k-",lw=1.4,label=f"stacked, collapsed 1D ({n} exposures)"); ax.plot([],[],color="C0",lw=0.5,alpha=.6,label="single exposures (matched filter)")
    top=np.nanmax(fo[6:-6])*1.3; ax.set_ylim(min(0,np.nanpercentile(fo[6:-6],2)*1.3),top); ax.set_title("1D spectrum: single exposures vs stack",fontsize=FT,fontweight="bold"); ax.set_ylabel("F_λ [erg s⁻¹ cm⁻² Å⁻¹]"); ax.legend(fontsize=9,loc="upper right"); ax.tick_params(labelbottom=False)
    if z is not None:
        for ln,(l0,wt) in ZE.LINES.items():
            lz=l0*(1+z)/1e4
            if wl[0]<lz<wl[-1] and wt>=0.5: ax.axvline(lz,color="0.5",lw=0.6,ls=":")
    ax2=fig.add_subplot(gs1[1],sharex=ax)
    for i in range(n): ax2.plot(wl,F[i]-fo,color="C0",lw=0.5,alpha=0.3)
    ax2.axhline(0,color="k",lw=.6); ax2.set_ylim(-4*np.nanmedian(eo)*np.sqrt(n),4*np.nanmedian(eo)*np.sqrt(n)); ax2.set_ylabel("exposure − stack"); ax2.set_xlabel("Observed wavelength [µm]")
    R2=S["R2"].astype(float); M2=S["M2"].astype(float); C2=S["C2"].astype(float); V2=S["V2"].astype(float)
    # final 1D with lines
    ax=fig.add_subplot(gs[3,:]); ax.fill_between(wl,fl-el,fl+el,color="0.6",alpha=.4); ax.plot(wl,fl,"k-",lw=1.3,label=f"collapsed emission-line spectrum ({n} exposures)")
    top=np.nanmax(fl[6:-6])*1.4; ax.set_ylim(min(0,np.nanpercentile(fl[6:-6],2)*1.3),top); ax.set_xlim(wl[0],wl[-1]); ax.set_xlabel("Observed wavelength [µm]"); ax.set_ylabel("F_λ [erg s⁻¹ cm⁻² Å⁻¹]")
    ax.set_title(f"Final 1D spectrum, lines at z = {z:.3f}"+(f"  (z_true = {meta['z_true']:.3f})" if np.isfinite(meta['z_true']) else ""),fontsize=FT,fontweight="bold",loc="left"); ax.grid(alpha=.3); ax.legend(fontsize=9,loc="lower left")
    EN={"Halpha":"Hα","Hbeta":"Hβ","[OIII]5007":"[OIII]","[OIII]4959":"[OIII]","[OII]3727":"[OII]","[SII]6724":"[SII]","[SIII]9531":"[SIII]","[SIII]9069":"[SIII]","Pabeta":"Paβ","Pagamma":"Paγ","HeI10830":"HeI","Hgamma":"Hγ","[NII]6584":"[NII]","[FeII]12570":"[FeII]","[FeII]16440":"[FeII]","Paalpha":"Paα"}
    if z is not None:
        k2=0
        for ln,(l0,wt) in ZE.LINES.items():
            lz=l0*(1+z)/1e4
            if wl[0]<lz<wl[-1] and wt>0: ax.axvline(lz,color="C3",lw=0.8,ls=":"); ax.text(lz,top*(0.97-0.08*(k2%2)),EN.get(ln,ln),color="C3",fontsize=13,ha="center",va="top"); k2+=1
    fig.savefig(f"xmm_out/summary_{cat}_p1.png",dpi=80,bbox_inches="tight"); plt.close(fig)
    # ---------------- page 2: every exposure
    fig=plt.figure(figsize=(16,1.1*n+1.5)); gs2=GridSpec(n,3,figure=fig,wspace=0.06,hspace=0.6,left=0.2); fig.text(0.01,0.995,"2D spectra — all exposures",fontsize=18,fontweight="bold",va="top")
    for i in range(n):
        data=R2[i]; model=M2[i]+C2[i]; res=R2[i]-model; sgi=np.nanmedian(np.sqrt(V2[i])); v=max(5*sgi,2.0*np.nanmax(M2[i]))   # residual in flux units, same stretch as data and model
        for c_,(im,lo,hi,t) in enumerate([(data,-1.5*sgi,v,"Data"),(model,-1.5*sgi,v,"Model"),(res,-1.5*sgi,v,"Residual")]):
            a=fig.add_subplot(gs2[i,c_]); a.imshow(im.T,origin="lower",aspect="auto",cmap="gray_r",vmin=lo,vmax=hi,extent=[wl[0],wl[-1],-HW,HW]); a.set_xticks([]); a.set_yticks([])
            if i==0: a.set_title(t,fontsize=14,fontweight="bold",loc="left")
        fig.text(0.19,(gs2[i,0].get_position(fig).y0+gs2[i,0].get_position(fig).y1)/2,f"pass {units[i][1:4]} · SCA {int(units[i][-2:])}\nχ²/N = {chi2[i]:.2f}  ({S['npx'][i]} px)",fontsize=9,ha="right",va="center")
    fig.savefig(f"xmm_out/summary_{cat}_p2.png",dpi=80,bbox_inches="tight"); plt.close(fig); print("wrote pages for",cat)
if __name__=="__main__":
    if sys.argv[1]=="collect": collect(int(sys.argv[2]),sys.argv[3],sys.argv[4] if len(sys.argv)>4 else None)
    else: draw(int(sys.argv[2]))
