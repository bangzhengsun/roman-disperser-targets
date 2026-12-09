"""Redshift measurement with the Euclid-disperser method, ported for Roman spectra (joint-fit f_lambda + error per 44 A bin).

Method (sb_euclid_disperser_v6.products.redshift + patch_eudf/plot_stacks.py + halpha_rule.py, 2026-11 rules):
 1. continuum: 3-iteration line-clipped running median (window CONT_WIN bins) on f_nu; line spectrum = f_nu - continuum
 2. matched-filter S/N spectrum: Gaussian kernel sigma = max(1, galaxy extent along the dispersion / 2 / 2.45) bins,
    normalised by the MAD of the S/N spectrum
 3. line-template cross-correlation over 0 < z < 3.2 (step 0.0005) with the weighted LINES set (150 A band margins),
    score normalised by sqrt(sum of weights^2 in band); top 5 candidates > 0.01 apart
 4. quality: secure (>= 2 lines > 3 sigma and score > 6), tentative (score > 5 and a line > 5 sigma), else none;
    secure -> ambiguous if the runner-up has >= 85 % of the score and >= 2 lines; secure -> tentative if MAD > 2.5;
    > 5 peaks above 4 sigma -> none; rule E: a locked-doublet candidate within 85 % of the best wins;
    MAD veto: single-line tentative with MAD > 3 -> none
 5. Halpha rule: a single-line (>3 sigma) tentative with that line >= 5 sigma is re-identified as Halpha (z_rule),
    unless the line is broad (FWHM > 150 A)
    python zeuclid.py <joint.npz> <window source parquet> [out.csv]      (all free galaxies, compared with z_obs if present)
"""
import os, sys, json, numpy as np, pandas as pd
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit
BAND=(10000.0,19300.0); C_AA=2.99792458e18; DWL=44.0; SN2=float(os.environ.get("SN2","2.0")); CONT_WIN=int(os.environ.get("CONT_WIN","9")); MAD_VETO=3.0; BROAD_A=150.0
LINES={"[OII]3727":(3727.4,0.7),"Hgamma":(4340.5,0.3),"Hbeta":(4861.3,0.5),"[OIII]4959":(4958.9,0.5),"[OIII]5007":(5006.8,1.0),"Halpha":(6562.8,1.0),"[NII]6584":(6583.5,0.0),
       "[SII]6724":(6724.0,0.4),"[SIII]9069":(9068.6,0.4),"[SIII]9531":(9531.1,0.7),"HeI10830":(10830.3,0.5),"Pagamma":(10938.1,0.3),"[FeII]12570":(12566.8,0.3),
       "Pabeta":(12818.1,0.5),"[FeII]16440":(16440.0,0.3),"Paalpha":(18751.0,0.8)}
DOUBLET={"[OIII]5007":("[OIII]4959",0.335),"[SIII]9531":("[SIII]9069",0.40)}
HALPHA=6564.6; REST={"[OII]3727":3728.5,"Hgamma":4341.7,"Hbeta":4862.7,"[OIII]4959":4960.3,"[OIII]5007":5008.2,"Halpha":6564.6,"[NII]6584":6585.3,"[SII]6724":6725.5,"[SIII]9069":9071.1,"[SIII]9531":9533.2,"HeI10830":10832.1,"Pagamma":10941.1,"[FeII]12570":12570.0,"Pabeta":12821.6,"[FeII]16440":16440.0,"Paalpha":18756.1}
def continuum(WL,fnu,efnu):
    cont=np.nan_to_num(fnu); keep=np.isfinite(fnu)
    for _ in range(3):
        c=median_filter(np.where(keep,np.nan_to_num(fnu),np.nan_to_num(cont)),size=CONT_WIN,mode="nearest"); keep=keep&~((fnu-c)>3*efnu); cont=c
    return np.where(np.isfinite(fnu),cont,np.nan)
def redshift(WL,fl,efl,sig_gal):
    sg=max(1.0,sig_gal); kk=np.arange(-int(4*sg),int(4*sg)+1); ker=np.exp(-0.5*(kk/sg)**2)
    good=np.isfinite(fl)&np.isfinite(efl)&(efl>0)&(WL>BAND[0])&(WL<BAND[1])
    num=np.convolve(np.where(good,fl/efl**2,0),ker,mode="same"); den=np.convolve(np.where(good,1/efl**2,0),ker**2,mode="same")
    SN=np.where(den>0,num/np.sqrt(np.maximum(den,1e-300)),0.0); FL=np.where(den>0,num/np.maximum(den,1e-300),np.nan)
    mad=1.4826*np.median(np.abs(SN[good]-np.median(SN[good]))) if good.any() else 1.0; SNn=SN/max(mad,1.0)
    zs=np.arange(0.0,3.2,0.0005); score=np.zeros_like(zs)
    for ln,(l0,wt) in LINES.items():
        if wt==0: continue
        lz=l0*(1+zs); inside=(lz>BAND[0]+150)&(lz<BAND[1]-150); score+=np.where(inside,wt*np.interp(lz,WL,SNn,left=0,right=0),0)
    norm=np.zeros_like(zs)
    for ln,(l0,wt) in LINES.items():
        if wt>0: lz=l0*(1+zs); norm+=np.where((lz>BAND[0]+150)&(lz<BAND[1]-150),wt**2,0)
    score=score/np.sqrt(np.where(norm>0,norm,1))
    pk=[i for i in np.argsort(score)[::-1] if score[i]>0]; top=[]
    for i in pk:
        if all(abs(zs[i]-zs[j])>0.01 for j in top): top.append(i)
        if len(top)>=5: break
    def lines_at(z):
        out=[]
        for ln,(l0,wt) in LINES.items():
            lz=l0*(1+z)
            if BAND[0]<lz<BAND[1]: j=int(np.argmin(np.abs(WL-lz))); out.append((ln,round(float(lz)),round(float(SNn[j]),1),float(FL[j]) if np.isfinite(FL[j]) else None))
        # a line is a SEPARATE feature only if it is its own peak: the S/N must dip below half its value between it and
        # any stronger line (2026-12-07: the kernel-broadened wing of one 12-sigma line was read as [OIII]4959 next to 5007)
        keep=[]
        for ln,lz,sn,fl_ in out:
            j=int(np.argmin(np.abs(WL-lz))); sep=True
            for ln2,lz2,sn2,_ in out:
                if sn2<=sn or ln2==ln: continue
                j2=int(np.argmin(np.abs(WL-lz2))); lo,hi=sorted((j,j2))
                if hi-lo<=1 or np.min(SNn[lo:hi+1])>0.5*sn: sep=False; break
            keep.append((ln,lz,sn if sep else 0.0,fl_))
        return keep
    res=[]; MERGE=max(80.0,2.5*sg*DWL)   # Roman: lines closer than the matched-filter kernel are ONE feature (Euclid: fixed 80 A at 13.4 A/px)
    for i in top:
        L=lines_at(zs[i]); det=[]
        for l in sorted([l for l in L if l[2]>SN2],key=lambda l:-l[2]):   # 2026-12-05: a line counts at >= SN2 (2 sigma) provided the strongest is >= 3 sigma
            if all(abs(l[1]-d)>MERGE for d in det): det.append(l[1])
        nl=len(det) if (det and max(l[2] for l in L)>3) else 0
        res.append(dict(z=round(float(zs[i]),4),score=round(float(score[i]),2),n_lines_sn3=nl,lines=L,merge_A=MERGE))
    best=res[0] if res else None; q="none"
    if best:
        q="secure" if (best["n_lines_sn3"]>=2 and best["score"]>6) else ("tentative" if (best["score"]>5 and max(l[2] for l in best["lines"])>5) else "none")
        if q=="secure" and len(res)>1 and res[1]["score"]>0.85*best["score"] and res[1]["n_lines_sn3"]>=2: q="ambiguous"
        if q=="secure" and mad>2.5: q="tentative"
        npk=int(np.sum((SNn>4)&(np.r_[SNn[1:],0]<=SNn)&(np.r_[0,SNn[:-1]]<SNn)&(WL>BAND[0])&(WL<BAND[1])))
        if npk>5: q="none"
    return dict(best=best,candidates=res,quality=q,sn_scatter_raw=float(mad),SNn=SNn,FL=FL)
def locked_doublet(c):
    if not c: return False
    L={l[0]:l for l in c["lines"]}
    for main,(partner,ratio) in DOUBLET.items():
        if main in L and partner in L and L[main][2]>=5 and L[partner][2]>=3 and L[main][3] and L[partner][3] and L[main][3]>0 and 0.5*ratio<L[partner][3]/L[main][3]<2.0*ratio and abs(L[main][1]-L[partner][1])>c.get("merge_A",80.0): return True   # the pair must be resolved by the kernel (a broad single line is not a doublet)
    return False
def n_lines_of(best):
    if not best: return 0
    det=[]; MERGE=best.get("merge_A",80.0)
    for l in sorted([l for l in best["lines"] if l[2]>SN2],key=lambda l:-l[2]):
        if all(abs(l[1]-d)>MERGE for d in det): det.append(l[1])
    return len(det) if (det and max(l[2] for l in best["lines"])>3) else 0
def gauss(x,A,mu,sig,c): return A*np.exp(-0.5*((x-mu)/sig)**2)+c
def measure(WL,flam,eflam,sig_gal_bins):
    """full Euclid chain on one spectrum (WL in A, f_lambda); returns a flat dict"""
    fnu=flam*WL**2/C_AA*1e29; efnu=eflam*WL**2/C_AA*1e29; cont=continuum(WL,fnu,efnu); fl=fnu-cont
    Zr=redshift(WL,fl,efnu,sig_gal_bins); doublet_rule=False; veto=False; doublet_veto=False
    # doublet-ratio veto (2026-12-04, user rule): a candidate whose [OIII]4959/5007 (or [SIII]9069/9531) are both > 3 sigma with a
    # flux ratio outside x2 of theory (0.335 / 0.40) is physically impossible -> drop it; the next candidate becomes best
    def bad_doublet(c):
        L={l[0]:l for l in c["lines"]}
        for main,(partner,ratio) in DOUBLET.items():
            if main in L and partner in L and L[main][2]>3 and L[partner][2]>3 and L[main][3] and L[partner][3] and L[main][3]>0 and abs(L[main][1]-L[partner][1])>c.get("merge_A",80.0):
                r=L[partner][3]/L[main][3]
                if not (0.5*ratio<r<2.0*ratio): return True
        return False
    cands=[c for c in Zr["candidates"] if not bad_doublet(c)]; doublet_veto=len(cands)<len(Zr["candidates"]) and (not Zr["candidates"] or Zr["candidates"][0] is not (cands[0] if cands else None))
    Zr["candidates"]=cands; best=cands[0] if cands else None; q=Zr["quality"]
    if doublet_veto:   # re-derive the quality for the new best, with the same rules as redshift()
        q="none"
        if best:
            q="secure" if (best["n_lines_sn3"]>=2 and best["score"]>6) else ("tentative" if (best["score"]>5 and max(l[2] for l in best["lines"])>5) else "none")
            if q=="secure" and len(cands)>1 and cands[1]["score"]>0.85*best["score"] and cands[1]["n_lines_sn3"]>=2: q="ambiguous"
            if q=="secure" and Zr["sn_scatter_raw"]>2.5: q="tentative"
    if best and not locked_doublet(best):
        alt=[c for c in Zr["candidates"][1:] if c["score"]>=0.85*best["score"] and locked_doublet(c)]
        if alt: best=alt[0]; doublet_rule=True; q="secure" if (best["n_lines_sn3"]>=2 and best["score"]>6) else q
    # rule M (2026-12-07, Roman): a candidate with >= 2 separate lines within 90 % of the best score beats a single-line best
    # (the score is normalised by sqrt(sum w^2) of the lines in band, so a lone [OII] at z 3 can outscore [OII]+[OIII] at z 2)
    multi_rule=False
    if best and best["n_lines_sn3"]<=1:
        alt=[c for c in Zr["candidates"][1:] if c["n_lines_sn3"]>=2 and c["score"]>=0.9*best["score"]]
        if alt: best=alt[0]; multi_rule=True; q="secure" if (best["n_lines_sn3"]>=2 and best["score"]>6) else ("tentative" if best["score"]>5 else q)
    if q=="tentative" and Zr["sn_scatter_raw"]>MAD_VETO and n_lines_of(best)<=1: q="none"; veto=True
    zbest=best["z"] if best and q!="none" else None; zerr=None; fwhm=None; strongest=None
    if zbest is not None:
        cand=sorted([l for l in best["lines"] if l[0] in REST],key=lambda l:-l[2]); strongest=cand[0] if cand else None
        if strongest:
            lz=strongest[1]; s=(WL>lz-160)&(WL<lz+160)&np.isfinite(fl)
            try:
                p0=[np.nanmax(fl[s]),lz,25.0,0.0]; popt,_=curve_fit(gauss,WL[s],fl[s],p0=p0,sigma=efnu[s],maxfev=4000); fwhm=2.355*abs(popt[2]); zerr=fwhm/REST[strongest[0]]
            except Exception: fwhm=None
            if fwhm is None or fwhm>400: fwhm=60.0; zerr=fwhm/REST[strongest[0]]
    nl=n_lines_of(best) if zbest is not None else 0
    broad=bool(zbest is not None and nl<=1 and fwhm is not None and fwhm>BROAD_A)
    z_rule,line_rule,rule_on=zbest,(strongest[0] if strongest else None),False
    if zbest is not None and q=="tentative" and nl<=1 and strongest and strongest[2]>=5 and not broad:
        z_rule=round(float(REST[strongest[0]]*(1+zbest)/HALPHA-1),4); line_rule="Halpha"; rule_on=True
    return dict(z=zbest,z_err=zerr,quality=q,line=strongest[0] if strongest else None,line_sn=strongest[2] if strongest else None,fwhm_A=fwhm,n_lines_sn3=nl,score=best["score"] if best else None,
                z_rule=z_rule,line_rule=line_rule,rule_single_is_halpha=rule_on,doublet_rule=doublet_rule,multi_rule=multi_rule,doublet_veto=doublet_veto,mad=Zr["sn_scatter_raw"],veto_mad=veto,z2=Zr["candidates"][1]["z"] if len(Zr["candidates"])>1 else None,score2=Zr["candidates"][1]["score"] if len(Zr["candidates"])>1 else None)
def main(jf,win,out=None):
    J=np.load(jf,allow_pickle=True); MS=pd.DataFrame.from_records(J["sources"]); wl=J["wl_c"]*1e4; spec=J["spec_free"].item(); err=J["err_free"].item(); W=pd.read_parquet(win)
    rows=[]
    for m in range(len(MS)):
        if str(m) not in spec: continue
        q=MS.loc[m]; dd=np.hypot((W.ra-q.ra)*np.cos(np.radians(q.dec)),W.dec-q.dec)*3600; k=int(np.argmin(dd))
        if dd[k]>0.2: continue
        u=W.iloc[k]
        if u.star: continue
        f=np.asarray(spec[str(m)],float); e=np.asarray(err[str(m)],float)
        if np.isfinite(f).sum()<40: continue
        hy=float(np.clip(np.ceil(3*float(u.fluxfrac_radius_50)/0.11),6,20)); sig_gal=(2*hy/4.0)/2.0/2.45   # along-dispersion extent in 44-A bins (~4 px per bin)
        r=measure(wl,f,e,sig_gal); r.update(unit_src=int(W.index[k]),m=m,mag=float(u.mag),re=float(u.fluxfrac_radius_50),snr=float(np.nanmedian(f/e)),z_true=float(u.z_obs) if "z_obs" in W.columns else np.nan,nbins=int(np.isfinite(f).sum())); rows.append(r)
    R=pd.DataFrame(rows); out=out or jf.replace("joint.npz","zeuclid.csv"); R.to_csv(out,index=False); print(f"{len(R)} galaxies -> {out}")
    return R
if __name__=="__main__": main(*sys.argv[1:])
