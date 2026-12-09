"""Redshift fitting core (extracted from r6_redshift.py so that targets mode can use it without the truth catalogue).
Model: Legendre continuum (CDEG) + non-negative bin-integrated Gaussian lines at the Roman grism lines; chi2(z) on a
0.0005 grid; Halpha-first decision, [OIII]/Hbeta/[OII] hypothesis only if it wins by > 16 in chi2.
"""
import os, numpy as np
from scipy.optimize import nnls
from scipy.special import erf
DLAM=44.0; CDEG=3; ZGRID=np.arange(0.0,3.0,0.0005); EDGE=5
LINES=[("Ha+NII",6563.0,1.0),("SII",6725.0,None),("OIII",5007.0,1.0),("OIII4959",4959.0,"OIII/3"),("Hb",4861.0,None),("OII",3727.0,None),
       ("SIII9531",9531.0,1.0),("SIII9069",9069.0,"SIII/2.48"),("Pab",12818.0,None),("HeI",10830.0,None),("Pag",10938.0,None)]
HA_SET=("Ha+NII","SII"); O3_SET=("OIII","OIII4959","Hb","OII"); S3_SET=("SIII9531","SIII9069","Pab","HeI","Pag")   # low-z hypothesis: [SIII] doublet (ratio fixed) + Paschen/HeI
SL=float(os.environ.get("SL","25")); HYP_MARGIN=float(os.environ.get("HYP_MARGIN","16"))
def chi_curve(x,y,W,C,Q,names_use,sl=None):
    """chi2(z) and fitted amplitudes for the given line subset; bin-integrated Gaussians of sigma sl (A)"""
    sl=SL if sl is None else sl; chi=np.full(len(ZGRID),np.inf); amps={}
    for iz,z in enumerate(ZGRID):
        cols=[]; names=[]
        for name,l0,tie in LINES:
            if name not in names_use: continue
            lam=l0*(1+z)
            if lam<x.min()-DLAM or lam>x.max()+DLAM: continue
            g=0.5*(erf((x+DLAM/2-lam)/(np.sqrt(2)*sl))-erf((x-DLAM/2-lam)/(np.sqrt(2)*sl)))/DLAM   # bin-averaged, unit flux
            cols.append(g*W); names.append(name)
        if not cols: continue
        L=np.stack(cols,1)
        if "OIII4959" in names and "OIII" in names:
            i4,i5=names.index("OIII4959"),names.index("OIII"); L[:,i5]+=L[:,i4]/3; L=np.delete(L,i4,1); names.pop(i4)
        if "SII" in names and "Ha+NII" in names:
            i2,i1=names.index("SII"),names.index("Ha+NII"); L[:,i1]+=0.25*L[:,i2]; L=np.delete(L,i2,1); names.pop(i2)
        elif "SII" in names: L=np.delete(L,names.index("SII"),1); names.remove("SII")
        if "SIII9069" in names and "SIII9531" in names:
            i9,i5=names.index("SIII9069"),names.index("SIII9531"); L[:,i5]+=L[:,i9]/2.48; L=np.delete(L,i9,1); names.pop(i9)
        elif "SIII9069" in names: L=np.delete(L,names.index("SIII9069"),1); names.remove("SIII9069")
        Lp=L-Q@(Q.T@L); yp=y-Q@(Q.T@y); a,_=nnls(Lp,yp); chi[iz]=np.sum((yp-Lp@a)**2); amps[iz]=dict(zip(names,a))
    return chi,amps
def fit_z(wlA,f,sig):
    """Halpha-first: z from the Halpha(+[SII]) hypothesis over the Halpha window; switch to the [OIII]/Hbeta/[OII]
    hypothesis only if it beats it by > 16 in chi2 (i.e. a second line confirms it). Returns z, dchi2, chi curve, chi_cont."""
    ok=np.isfinite(f)&np.isfinite(sig)&(sig>0); x=wlA[ok]; y=f[ok]/sig[ok]; W=1/sig[ok]
    u=(x-x.mean())/(0.5*(x.max()-x.min())); C=np.polynomial.legendre.legvander(u,CDEG)*W[:,None]; Q,_=np.linalg.qr(C)
    chi_c=np.sum((y-Q@(Q.T@y))**2)
    chiH,_=chi_curve(x,y,W,C,Q,HA_SET); chiO,_=chi_curve(x,y,W,C,Q,O3_SET)
    iH=int(np.argmin(chiH)); iO=int(np.argmin(chiO))
    if chiH[iH]-chiO[iO]>16: iz,chi=iO,chiO
    else: iz,chi=iH,chiH
    return ZGRID[iz],chi_c-chi[iz],np.minimum(chiH,chiO),chi_c
def fit_z_full(wlA,f,sig,edge=EDGE,ferr=None,re_arcsec=0.0):
    """as fit_z, plus: hypothesis name (Ha | OIII | SIII), fitted line fluxes at z_best, the alternative hypotheses' dchi2,
    and the second-best peak.  edge: bins dropped at both ends; ferr: fractional continuum model error in quadrature;
    re_arcsec: half-light radius -> line width sigma = sqrt(SL^2 + (0.7 * r_e/0.11 px * 11 A/px)^2) (extended sources
    have morphologically broadened lines; a 25-A template then mis-identifies a broad single line as a doublet)."""
    ferr=float(os.environ.get("ZFERR","0.02")) if ferr is None else ferr
    sl=float(np.sqrt(SL**2+(0.7*re_arcsec/0.11*11.0)**2))
    f=np.asarray(f,float).copy(); sig=np.asarray(sig,float).copy()
    if edge: f[:edge]=np.nan; f[-edge:]=np.nan
    if ferr>0:
        ok0=np.isfinite(f); sm=np.full_like(f,np.nan); sm[ok0]=np.convolve(np.pad(f[ok0],7,mode="edge"),np.ones(15)/15,mode="valid"); sig=np.sqrt(sig**2+(ferr*np.abs(sm))**2)
    ok=np.isfinite(f)&np.isfinite(sig)&(sig>0); x=wlA[ok]; y=f[ok]/sig[ok]; W=1/sig[ok]
    u=(x-x.mean())/(0.5*(x.max()-x.min())); C=np.polynomial.legendre.legvander(u,CDEG)*W[:,None]; Q,_=np.linalg.qr(C)
    chi_c=np.sum((y-Q@(Q.T@y))**2)
    hyps={"Ha":chi_curve(x,y,W,C,Q,HA_SET,sl),"OIII":chi_curve(x,y,W,C,Q,O3_SET,sl),"SIII":chi_curve(x,y,W,C,Q,S3_SET,sl)}
    best={h:int(np.argmin(c)) for h,(c,a) in hyps.items()}; d={h:float(chi_c-hyps[h][0][best[h]]) for h in hyps}
    def multi(h):   # (n lines >= 3 sigma, n lines >= 2 sigma) of hypothesis h at its best z; lines closer than 2.5 sigma_line to a stronger one are the SAME feature
        la_=lines_at_z(x,y,W,Q,ZGRID[best[h]],sl,untie=("SII","OIII4959","SIII9069"))   # for COUNTING, every line free (the tied fits stay for the fluxes)
        items=sorted([(v["flux"]/v["err"],v["wl_um"]*1e4) for v in la_.values() if v["err"]>0],reverse=True); det=[]
        for snv,lam_ in items:
            if all(abs(lam_-d)>2.5*sl for d in det): det.append(lam_)
            else: continue
            det_sn=snv
        kept=[snv for snv,lam_ in items if lam_ in det]
        return (sum(1 for v in kept if v>=3),sum(1 for v in kept if v>=2))
    ml={h:multi(h) for h in hyps}; is_multi={h:(ml[h][0]>=1 and ml[h][1]>=2) for h in hyps}
    hyp="Ha"
    for h in ("OIII","SIII"):
        if d[h]-d[hyp]>HYP_MARGIN: hyp=h                                   # Halpha first; another hypothesis must beat it by HYP_MARGIN ...
        elif is_multi[h] and not is_multi[hyp] and d[h]>=d[hyp]: hyp=h    # ... unless it is multi-line (>=3 sigma + >=2 sigma) and Halpha is not (2026-12-05)
    iz=best[hyp]; chi,amps=hyps[hyp]; curve=np.min(np.array([hyps[h][0] for h in hyps]),0); dd=chi_c-curve
    far=np.abs(ZGRID-ZGRID[iz])>0.02; d2=float(np.nanmax(dd[far])) if far.any() else np.nan
    alt=max(v for h,v in d.items() if h!=hyp)
    la=lines_at_z(x,y,W,Q,ZGRID[iz],sl)
    return dict(z=float(ZGRID[iz]),dchi2=d[hyp],hyp=hyp,dchi2_alt=float(alt),dchi2_hyps=d,dchi2_second=d2,lines={k:float(v) for k,v in amps.get(iz,{}).items()},
                lines_all=la,n_lines_3sig=int(sum(1 for v in la.values() if v["flux"]>3*v["err"])),n_lines_2sig=int(sum(1 for v in la.values() if v["flux"]>2*v["err"])),multi_line=bool(is_multi[hyp]),chi_cont=float(chi_c),nbins=int(ok.sum()),sigma_line_A=sl)
def lines_at_z(x,y,W,Q,z,sl=None,untie=()):
    """all lines fitted together at a fixed z (non-negative), 1-sigma errors from the normal matrix. Tied: [OIII]4959 = 5007/3,
    [SIII]9069 = 9531/2.48, [SII] = 0.25 Halpha (never free: [SII] without Halpha is unphysical)."""
    sl=SL if sl is None else sl; cols=[]; names=[]
    for name,l0,tie in LINES:
        lam=l0*(1+z)
        if lam<x.min()-DLAM or lam>x.max()+DLAM: continue
        g=0.5*(erf((x+DLAM/2-lam)/(np.sqrt(2)*sl))-erf((x-DLAM/2-lam)/(np.sqrt(2)*sl)))/DLAM; cols.append(g*W); names.append(name)
    if not cols: return {}
    L=np.stack(cols,1)
    for part,main,ratio in [("OIII4959","OIII",1/3),("SIII9069","SIII9531",1/2.48),("SII","Ha+NII",0.25)]:
        if part in untie: continue   # left free (for line counting only)
        if part in names and main in names: ip,im=names.index(part),names.index(main); L[:,im]+=ratio*L[:,ip]; L=np.delete(L,ip,1); names.pop(ip)
        elif part in names: L=np.delete(L,names.index(part),1); names.remove(part)
    Lp=L-Q@(Q.T@L); yp=y-Q@(Q.T@y); a,_=nnls(Lp,yp)
    try: err=np.sqrt(np.clip(np.diag(np.linalg.pinv(Lp.T@Lp)),0,None))
    except Exception: err=np.full(len(a),np.nan)
    rest={nm:l for nm,l,_ in LINES}
    return {n:dict(flux=float(fl),err=float(e),wl_um=float(rest[n]*(1+z)/1e4)) for n,fl,e in zip(names,a,err)}
