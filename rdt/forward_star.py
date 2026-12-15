"""R2/R3 core: forward-render a source's F158-coadd stamp into its order-1 trace on the grism SCA,
and compare the MODEL cross-dispersion stack with the DATA stack built by the same method.

Stamp: coadd cutout -> SCA frame on a grid of 1/FINE px across the dispersion (x) and 1 px along it
(y), via the skycell's catalogue-fitted affine (sky->coadd px) and the measured detector axes.
Dispersal: optical-model shifts per wavelength; bilinear ALONG the dispersion (y), nearest 1/FINE bin
ACROSS it, then the 3 sub-bins summed into the detector pixel = exact pixel box across.
With K = delta, the model/data stack residual IS the matching kernel the stamp still needs.
Memory: cutouts and a small per-star canvas only (<1 GB).
"""
from rdt import config
import os, numpy as np, asdf, glob, pandas as pd, pyarrow.parquet as pq
from scipy.ndimage import map_coordinates
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rdt import geometry as G
from roman_disperser.pipeline import load_sensitivities
from roman_disperser import paths
from roman_disperser.elements import GRISM

ROOT=config.OCT_ROOT
# unit = (exposure, SCA, roll): defaults are the R2/R3 development unit. roll = roll_ref of the L2 (0/10/170/180 for
# rolls 1001-1004); the pointing is (10.0, 0.0, roll) and the detector axes on sky rotate by exactly the roll.
# ---- data layer: SIM=oct (October 4-roll run, L2 = <E>/<E>_wfi<SCA>_grism_cal.asdf, pointing (10,0,roll)) or
#      SIM=xmm (XMM-LSS fixes1: L2 = out_l2/<E>/grism_<E>_detSCA<nn>_l2.asdf, pointing (UNIT_RA, UNIT_DEC, UNIT_ROLL) with
#      UNIT_ROLL = WFICENPA = pa_aperture + 60; unit tag p<pass>_wfi<nn>)
SIM=config.SIM; XMM_ROOT=config.XMM_ROOT
if SIM=="xmm": ROOT=XMM_ROOT
E=os.environ.get("UNIT_E","r0001601001001001001_0001"); SCA=int(os.environ.get("UNIT_SCA","5")); ROLL=float(os.environ.get("UNIT_ROLL","0")); NX=4088
POINTING=(float(os.environ.get("UNIT_RA","10.0")),float(os.environ.get("UNIT_DEC","0.0")),ROLL)
if SIM=="flight":
    # flight data: the unit's effective pointing comes from the alignment table (rdt.align), not from UNIT_ROLL
    from rdt import flight as _FL
    ROOT=_FL.ROOT
    if "UNIT_E" in os.environ: POINTING=_FL.unit_pointing(E,SCA,aligned=os.environ.get("RDT_NOALIGN","0")!="1"); ROLL=POINTING[2]
def unit_tag(E,sca):
    if SIM=="flight": return _FL.unit_tag(E,sca)
    return (f"p{E.split('.')[1]}_wfi{sca:02d}" if SIM=="xmm" else f"{E[-9:-5]}_wfi{sca:02d}")
def l2_path(E,sca,root=None):
    root=root or ROOT
    if SIM=="flight": return _FL.l2_path(E,sca,root)
    return f"{root}/out_l2/{E}/grism_{E}_detSCA{sca:02d}_l2.asdf" if SIM=="xmm" else f"{root}/{E}/{E}_wfi{sca:02d}_grism_cal.asdf"
def pointing_of(E,sca,roll):
    """(ra, dec, PA) the optical model needs for one unit: (10, 0, roll) in the October simulation, the aligned effective
    pointing of the unit for flight data."""
    if SIM=="flight": return _FL.unit_pointing(E,sca,aligned=os.environ.get("RDT_NOALIGN","0")!="1")
    return (float(os.environ.get("UNIT_RA","10.0")),float(os.environ.get("UNIT_DEC","0.0")),float(roll))
UNIT=unit_tag(E,SCA)
NAT=0.11; NATC=0.055; FINE=3; H=8.0; NBIN=64; AX_X,AX_Y=-149.37+ROLL,-60.65+ROLL   # measured on 1001/WFI05 (roll 0); gwcs confirms +roll for the others
import os
BOX=os.environ.get("BOX","0")=="1"      # 1: apply the pixel box in the operator; 0 (default): stamp already has it
STAMP=os.environ.get("STAMP","coadd")        # "coadd" or "stpsf" (per-band GRISM1 PSF stamp; box applied in the operator)
HX=12; HY=6                      # stamp half-size: +-HX native px across, +-HY along

class CatAffine:
    def __init__(self,f):
        t=pq.read_table(f.replace("_coadd.asdf","_cat.parquet"),columns=["ra","dec","x_centroid","y_centroid"]).to_pandas()
        self.ra0,self.dec0=t.ra.median(),t.dec.median(); self.cd=np.cos(np.radians(self.dec0))
        A=np.c_[np.ones(len(t)),(t.ra-self.ra0)*self.cd,t.dec-self.dec0]
        self.cx=np.linalg.lstsq(A,t.x_centroid,rcond=None)[0]; self.cy=np.linalg.lstsq(A,t.y_centroid,rcond=None)[0]
    def xy(self,ra,dec):
        ra=np.asarray(ra,float); dec=np.asarray(dec,float); A=np.stack([np.ones_like(ra),(ra-self.ra0)*self.cd,dec-self.dec0],-1); return A@self.cx,A@self.cy

def binned(X,V,edges,xc):
    idx=np.digitize(X,edges)-1; p=np.full(len(xc),np.nan)
    for k in range(len(xc)):
        s=idx==k
        if s.sum()>=5: p[k]=np.median(V[s])
    g=~np.isnan(p); return xc[g],p[g]/np.nanmax(p)
def fwhm(x,p):
    k=int(np.argmax(p)); h=.5*p[k]; lo=np.where(p[:k]<h)[0]; hi=np.where(p[k:]<h)[0]
    if not len(lo) or not len(hi): return np.nan
    i=lo[-1]; a=x[i]+(h-p[i])/(p[i+1]-p[i])*(x[i+1]-x[i]); j=k+hi[0]; b=x[j-1]+(p[j-1]-h)/(p[j-1]-p[j])*(x[j]-x[j-1]); return b-a
def sig2(x,p,r=3.0):
    m=np.abs(x)<r; w=np.clip(p[m],0,None); mu=(x[m]*w).sum()/w.sum(); return ((x[m]-mu)**2*w).sum()/w.sum()

REPAIR=os.environ.get("REPAIR","1")=="1"   # repair corrupted coadd cores (negative weights / negative spikes) before stamping
def repair_cut(cut,wcut,ecut):
    """L3 coadd cores of bright sources carry drizzle/outlier artefacts: pixels with weight <= 0 and values down to -7e4.
    Mask them (weight <= 0, or data < -5 err, or |data| > 50x the median of the 8 neighbours) and fill by the median of the
    surrounding good pixels, iterating outward. Returns the repaired cut and the number of repaired pixels."""
    from scipy.ndimage import median_filter, binary_dilation
    bad=~np.isfinite(cut)
    if wcut is not None: bad|=~(wcut>0)
    if ecut is not None: bad|=cut<-5*np.abs(ecut)
    med=median_filter(np.where(bad,0,cut),size=3,mode="nearest"); bad|=np.abs(cut)>50*np.abs(med)+5*np.nanstd(cut[~bad]) if (~bad).any() else bad
    out=cut.copy(); n=int(bad.sum()); it=0
    while bad.any() and it<20:
        g=~bad; filled=median_filter(np.where(g,out,np.nan),size=3,mode="nearest")
        # nan-aware: use a generic filter via nanmedian on 3x3 neighbourhoods
        from numpy.lib.stride_tricks import sliding_window_view
        pad=np.pad(np.where(g,out,np.nan),1,mode="edge"); win=sliding_window_view(pad,(3,3)); filled=np.nanmedian(win.reshape(win.shape[0],win.shape[1],-1),axis=2)
        can=bad&np.isfinite(filled); out[can]=filled[can]; bad&=~can; it+=1
    return out,n
def stamp_from_coadd(D,w,ra,dec,hy=None,W=None,E=None,ux=None,uy=None,natc=None):
    hy=HY if hy is None else int(hy)
    """stamp[j,i]: j along y (1 px, -HY..HY), i across x (1/FINE px, -HX..HX); unit sum; centred on the catalogue position.
    ux, uy: sky displacement (east, north) [deg] per detector pixel along x and y; default = the simulation's measured
    axes (AX_X, AX_Y, 0.11"/px). Flight data pass the unit's own axes (flight.detector_axes). natc: image pixel scale."""
    natc=NATC if natc is None else natc
    ux=np.array([np.sin(np.radians(AX_X)),np.cos(np.radians(AX_X))])*NAT/3600 if ux is None else np.asarray(ux,float)
    uy=np.array([np.sin(np.radians(AX_Y)),np.cos(np.radians(AX_Y))])*NAT/3600 if uy is None else np.asarray(uy,float)
    gi=np.arange(-HX,HX+1e-9,1/FINE); gj=np.arange(-hy,hy+1,1.0); II,JJ=np.meshgrid(gi,gj)
    dra=(II*ux[0]+JJ*uy[0])/np.cos(np.radians(dec)); ddec=II*ux[1]+JJ*uy[1]
    px,py=w.xy(ra+dra,dec+ddec); x0,y0=int(px.min())-3,int(py.min())-3; x1,y1=int(px.max())+4,int(py.max())+4
    if x0<0 or y0<0 or x1>D.shape[1] or y1>D.shape[0]: raise ValueError("stamp outside the coadd")
    cut=np.asarray(D[y0:y1,x0:x1],np.float32)
    if REPAIR:
        cut,_=repair_cut(cut,np.asarray(W[y0:y1,x0:x1],np.float32) if W is not None else None,np.asarray(E[y0:y1,x0:x1],np.float32) if E is not None else None)
    cut=cut-np.median(np.r_[cut[0],cut[-1],cut[:,0],cut[:,-1]])
    st=map_coordinates(cut,[py-y0,px-x0],order=3,mode="constant",cval=0.0)*(NAT/natc)**2/FINE   # flux per (1 px x 1/FINE px) cell
    return np.clip(st,0,None), gi, gj

# ---- analytic stamps from the truth catalogue (XMM sims: no imaging). Same conventions as roman_disperser/sersic.py:
#      r = sqrt(x_rot^2 + (y_rot/ba)^2) with r_e along the major axis, theta = pa - pointing_PA + 150 deg CCW from +x (SCA
#      frame), profile truncated to the simulator's galaxy box (GAL_NPIX native px) and normalised there; convolved with the
#      STPSF GRISM1 PSF at SERSIC_LAM; cells = 1 px along y x 1/FINE px across x (flux per cell, like the coadd stamps).
GAL_NPIX=int(os.environ.get("GAL_NPIX","30")); SERSIC_LAM=float(os.environ.get("SERSIC_LAM","1.5")); SUB=12
_PSFK={}
def stpsf_image(lam_um,sca,filt="GRISM1"):
    """raw STPSF OVERDIST image (4x oversampled) and its pixel scale, disk-cached"""
    key=(round(lam_um,3),sca,filt); cdir=config.STPSF_CACHE; cf=os.path.join(cdir,f"raw_sca{sca:02d}_{filt}_{key[0]:.3f}.npz")
    if os.path.exists(cf): C=np.load(cf); return C["im"],float(C["scl"])
    import stpsf
    wfi=stpsf.roman.WFI(); wfi.filter=filt; wfi.detector=f"WFI{sca:02d}"; wfi.detector_position=(2047,2047)
    p=wfi.calc_psf(monochromatic=lam_um*1e-6,fov_arcsec=4.0,oversample=4); im=np.asarray(p["OVERDIST"].data,float); scl=float(p["OVERDIST"].header["PIXELSCL"])
    try: os.makedirs(cdir,exist_ok=True); np.savez(cf,im=im,scl=scl)
    except Exception: pass
    return im,scl
def _psf_kernel(sca,lam):
    key=(sca,round(lam,3))
    if key not in _PSFK:
        im,scl=stpsf_image(lam,sca); c=(im.shape[0]-1)/2; s=NAT/scl/SUB   # fine step (1/SUB px) in PSF-image px
        h=int(min(c/s, 3.0*SUB))   # +-3 px kernel
        gy,gx=np.mgrid[-h:h+1,-h:h+1]; k=map_coordinates(im,[c+gy*s,c+gx*s],order=3,mode="constant",cval=0.0); k=np.clip(k,0,None); _PSFK[key]=k/k.sum()
    return _PSFK[key]
def stamp_sersic(n,re_arcsec,pa_deg,ba,hy,sca,pointing_pa=None,lam=None):
    """stamp[j,i] on the (gj x gi) grid of stamp_from_coadd, unit sum within the stamp; also the fraction of the
    box-truncated profile that the stamp contains (to convert fitted flux to total flux). n<=0 or re<=0: a point source."""
    from scipy.signal import fftconvolve
    hy=int(hy); lam=SERSIC_LAM if lam is None else lam; pointing_pa=ROLL if pointing_pa is None else pointing_pa
    gi=np.arange(-HX,HX+1e-9,1/FINE); gj=np.arange(-hy,hy+1,1.0)
    xf=np.arange(-HX-1.5/SUB,HX+1.5/SUB+1e-9,1/SUB); yf=np.arange(-hy-(SUB/2-0.5)/SUB,hy+(SUB/2-0.5)/SUB+1e-9,1/SUB)   # SUB/FINE fine samples per cell across, SUB along
    X,Y=np.meshgrid(xf,yf)
    if n<=0 or re_arcsec<=0:
        img=np.zeros_like(X); img[np.argmin(np.abs(yf)),np.argmin(np.abs(xf))]=1.0; frac=1.0
    else:
        from scipy.special import gammaincinv
        th=np.radians(pa_deg-pointing_pa+150.0); ct,st_=np.cos(th),np.sin(th); xr=X*ct+Y*st_; yr=-X*st_+Y*ct
        re_px=max(re_arcsec/NAT,0.1/4); r=np.sqrt(xr**2+(yr/max(ba,0.01))**2); bn=gammaincinv(2*np.clip(n,0.01,10),0.5)
        img=np.exp(-bn*((r/re_px)**(1/np.clip(n,0.01,10))-1.0)); box=(np.abs(X)<=GAL_NPIX/2)&(np.abs(Y)<=GAL_NPIX/2); img=np.where(box,img,0.0)
        # fraction inside our stamp of the simulator's box-normalised profile: evaluate the box on a coarse grid
        xb=np.arange(-GAL_NPIX/2,GAL_NPIX/2+1e-9,0.25); XB,YB=np.meshgrid(xb,xb); xrb=XB*ct+YB*st_; yrb=-XB*st_+YB*ct; rb=np.sqrt(xrb**2+(yrb/max(ba,0.01))**2); pb=np.exp(-bn*((rb/re_px)**(1/np.clip(n,0.01,10))-1.0))
        frac=float(pb[(np.abs(XB)<=HX)&(np.abs(YB)<=hy)].sum()/pb.sum())
        img=img/img.sum()
    k=_psf_kernel(sca,lam); img=fftconvolve(img,k,mode="same")
    ny,nx=len(gj),len(gi); img=img.reshape(ny,SUB,nx,SUB//FINE).sum((1,3))   # cells: SUB along x SUB/FINE across
    img=np.clip(img,0,None); return img/img.sum(),gi,gj,frac

_STPSF={}
def stpsf_stamp(lam_um, sca, filt="GRISM1"):
    """GRISM1 PSF at lam (OVERDIST, 4x oversampled, detector frame, NO pixel box) -> (gj x gi) stamp, unit sum."""
    key=(round(lam_um,3),sca,filt)
    if key not in _STPSF:   # disk cache: the stamp depends only on (lambda, SCA, filter); each STPSF call costs ~1 s
        cdir=config.STPSF_CACHE; cf=os.path.join(cdir,f"sca{sca:02d}_{filt}_{key[0]:.3f}.npz")
        if os.path.exists(cf):
            C=np.load(cf); _STPSF[key]=(C["st"],C["gi"],C["gj"]); return _STPSF[key]
    if key not in _STPSF:
        import stpsf
        wfi=stpsf.roman.WFI(); wfi.filter=filt; wfi.detector=f"WFI{sca:02d}"; wfi.detector_position=(2047,2047)
        p=wfi.calc_psf(monochromatic=lam_um*1e-6,fov_arcsec=4.0,oversample=4); im=np.asarray(p["OVERDIST"].data,float); scl=float(p["OVERDIST"].header["PIXELSCL"])
        gi=np.arange(-HX,HX+1e-9,1/FINE); gj=np.arange(-HY,HY+1,1.0); II,JJ=np.meshgrid(gi,gj); c=(im.shape[0]-1)/2; s=NAT/scl
        st=map_coordinates(im,[c+JJ*s, c+II*s],order=3,mode="constant",cval=0.0); st=np.clip(st,0,None)
        # integrate along y over each 1-px row (the along-dispersion pixel box is physical and always applied): average 5 sub-samples
        st=np.mean([map_coordinates(im,[c+(JJ+o)*s, c+II*s],order=3,mode="constant",cval=0.0) for o in np.linspace(-0.4,0.4,5)],axis=0)
        st=np.clip(st,0,None); _STPSF[key]=(st/st.sum(),gi,gj)
        try: os.makedirs(cdir,exist_ok=True); np.savez(cf,st=_STPSF[key][0],gi=gi,gj=gj)
        except Exception: pass
    return _STPSF[key]

def render_trace(stamp,gi,gj,xa,ya,ch,wl,sens,canvas_x0,canvas_y0,ny,nx,box=None):
    """Disperse the stamp: bilinear along y, nearest 1/FINE bin across x, 3 bins -> 1 detector px."""
    dx,dy=ch.shifts(xa,ya,wl); ok=np.isfinite(dx)&np.isfinite(dy); dx,dy,wk=dx[ok],dy[ok],sens[ok]
    fine=np.zeros((ny,nx*FINE))
    xi_all=(xa-G.PIX_ORIGIN-canvas_x0)+gi[None,:]+dx[:,None]              # (nwl, ni) across-dispersion position [canvas px, 0-indexed]
    for j,gjj in enumerate(gj):
        row=stamp[j]
        if row.sum()<=0: continue
        yy=(ya-G.PIX_ORIGIN-canvas_y0)+gjj+dy                                   # (nwl,) along-dispersion position
        yf=np.floor(yy).astype(int); fy=yy-yf
        xb=np.floor((xi_all+0.5)*FINE).astype(int)                              # nearest 1/FINE bin (pixel centres at integers)
        val=wk[:,None]*row[None,:]
        for ddy,wy in ((0,1-fy),(1,fy)):
            yi=yf+ddy; good=(yi>=0)&(yi<ny)
            np.add.at(fine,(np.broadcast_to(yi[:,None],xb.shape)[good[:,None]&(xb>=0)&(xb<nx*FINE)],xb[good[:,None]&(xb>=0)&(xb<nx*FINE)]),(val*wy[:,None])[good[:,None]&(xb>=0)&(xb<nx*FINE)])
    if (BOX if box is None else box):          # stamp = sky x PSF (no pixel response): integrate the 3 sub-bins = pixel box
        return fine.reshape(ny,nx,FINE).sum(2)
    # stamp already pixel-integrated (a coadd stamp carries the 0.11" imaging box; drizzle pixfrac=1 at 0.5 scale adds
    # no further box): the detector then POINT-samples the shifted, already-box-convolved profile at pixel centres.
    # Summing the sub-bins would apply the box twice (sigma^2 += 1/12: 1.65 -> 1.78 px, exactly what was measured).
    return fine.reshape(ny,nx,FINE)[:,:,FINE//2]*FINE

def main():
    stars=pd.read_parquet("r2_stars_wfi05_exp001.parquet"); import os; MLO,MHI,NMAX=float(os.environ.get("MLO",16.5)),float(os.environ.get("MHI",19.5)),int(os.environ.get("NMAX",24)); stars=stars[(stars.mag>MLO)&(stars.mag<MHI)].sort_values("mag").head(NMAX)
    edges=np.linspace(-H,H,NBIN+1); xc=0.5*(edges[:-1]+edges[1:])
    bands=[(1.00,1.31),(1.31,1.62),(1.62,1.93),(1.00,1.93)]; labels=["1.00-1.31","1.31-1.62","1.62-1.93","all"]
    wl=np.arange(1.00,1.93,0.0005); sens=np.asarray(load_sensitivities(paths.sensitivity_dir(element=GRISM),SCA,wl,["1"])["1"],float)
    with asdf.open(l2_path(E,SCA),lazy_load=True,memmap=True,ignore_missing_extensions=True) as af:
        r=af.tree["roman"]; rs=af.tree["romanisim"]; data=r["data"]
        pointing=(float(rs["radec"][0]),float(rs["radec"][1]),float(rs["roll"])+60.0)
        bg=float(np.median(np.asarray(data[1800:1900:7,1800:1900:7],np.float32)))
        be=G.Backend(); ch=G.Chain(be,SCA,pointing,order="1")
        DX={l:[] for l in labels}; DV={l:[] for l in labels}; MX={l:[] for l in labels}; MV={l:[] for l in labels}; nst=0
        affs={}; coadds={}
        for _,q in stars.iterrows():
            sc=q.skycell
            if sc not in affs:
                f=glob.glob(f"{ROOT}/r*/*_{sc}_f158_coadd.asdf")[0]; affs[sc]=CatAffine(f); coadds[sc]=f
            with asdf.open(coadds[sc],lazy_load=True,memmap=True,ignore_missing_extensions=True) as cf:
                stamp,gi,gj=stamp_from_coadd(cf.tree["roman"]["data"],affs[sc],q.ra,q.dec)
            xa,ya=ch.anchor(q.ra,q.dec); xa,ya=float(xa[0]),float(ya[0])
            px,py=ch.trace_at(xa,ya,wl); g=np.isfinite(px)&np.isfinite(py)
            if g.sum()<50: continue
            y0=int(np.floor(py[g].min()-G.PIX_ORIGIN))-HY-2; y1=int(np.ceil(py[g].max()-G.PIX_ORIGIN))+HY+3
            x0=int(np.floor(px[g].min()-G.PIX_ORIGIN))-HX-2; x1=int(np.ceil(px[g].max()-G.PIX_ORIGIN))+HX+3
            if y0<0 or x0<0 or y1>NX or x1>NX: continue
            ny,nx=y1-y0,x1-x0
            dblk=np.asarray(data[y0:y1,x0:x1],np.float32)-bg
            if STAMP=="stpsf":
                model=np.zeros((ny,nx))
                for (lo,hi),lamc in zip(bands[:3],(1.155,1.465,1.775)):
                    stb,gib,gjb=stpsf_stamp(lamc,SCA); sel=(wl>=lo)&(wl<hi)
                    model+=render_trace(stb,gib,gjb,xa,ya,ch,wl[sel],sens[sel],x0,y0,ny,nx,box=True)
            else:
                model=render_trace(stamp,gi,gj,xa,ya,ch,wl,sens,x0,y0,ny,nx)
            # scale model to data (one free amplitude per star: flat-f_lambda assumption is fine for a profile comparison)
            amp=(dblk*model).sum()/(model*model).sum(); model*=amp
            for (lo,hi),lab in zip(bands,labels):
                gg=g&(wl>=lo)&(wl<hi); pxs,pys=px[gg]-G.PIX_ORIGIN-x0,py[gg]-G.PIX_ORIGIN-y0; o=np.argsort(pys); pxs,pys=pxs[o],pys[o]
                for yy in range(int(np.ceil(pys.min())),int(np.floor(pys.max()))+1):
                    if not (0<=yy<ny): continue
                    xp=np.interp(yy,pys,pxs); xs=np.arange(nx)-xp; m=np.abs(xs)<=H
                    # one row mask for BOTH data and model: the data row must be detected (peak > 3 sigma of the
                    # background, sigma ~0.29 DN/s measured on this frame) -- an absolute 1 count/s cut discarded
                    # nearly every row of a mag-19 trace and left empty stacks
                    dseg=dblk[yy][m]; mseg=model[yy][m]
                    if dseg.max()<3*0.29 or dseg.sum()<=0 or mseg.sum()<=0: continue
                    DX[lab].append(xs[m]); DV[lab].append(dseg/dseg.sum()); MX[lab].append(xs[m]); MV[lab].append(mseg/mseg.sum())
            nst+=1
    print(f"{nst} stars rendered through the forward operator (stamp={STAMP}, K = delta, BOX={BOX if STAMP=='coadd' else True})\n")
    print(f"{'band':10s} {'data FWHM':>10s} {'model FWHM':>11s} {'ratio':>6s} {'sqrt(sig2_d - sig2_m)':>22s}")
    out={}
    for lab in labels:
        xd,pd_=binned(np.concatenate(DX[lab]),np.concatenate(DV[lab]),edges,xc); xm,pm=binned(np.concatenate(MX[lab]),np.concatenate(MV[lab]),edges,xc)
        s2=sig2(xd,pd_)-sig2(xm,pm); out[lab]=(xd,pd_,xm,pm)
        print(f"{lab:10s} {fwhm(xd,pd_):10.3f} {fwhm(xm,pm):11.3f} {fwhm(xd,pd_)/fwhm(xm,pm):6.3f} {('+' if s2>=0 else '-')+f'{np.sqrt(abs(s2)):.3f}':>22s} px")
    print("\n(last column: Gaussian-equivalent kernel sigma the model still needs; '-' means the model is already BROADER than the data)")
    fig,axes=plt.subplots(2,4,figsize=(18,7.5))
    for k,lab in enumerate(labels):
        xd,pd_,xm,pm=out[lab]
        for row,logy in ((0,False),(1,True)):
            ax=axes[row,k]; ax.plot(xd,pd_,"k-",lw=2.2,alpha=.45,label=f"data (FWHM {fwhm(xd,pd_):.2f})"); ax.plot(xm,pm,"C3-",lw=1.2,label=f"model, K=δ (FWHM {fwhm(xm,pm):.2f})")
            ax.set_xlim(-6,6); ax.grid(alpha=.3)
            if logy: ax.set_yscale("log"); ax.set_ylim(2e-4,1.4); ax.set_xlabel("cross-dispersion [native px]")
            else: ax.set_ylim(0,1.05); ax.set_title(f"{lab} um",fontsize=10); ax.legend(fontsize=7)
    fig.suptitle(f"Forward-rendered coadd stamps vs grism data, WFI{SCA:02d} exp001, {nst} stars — the residual is the kernel",y=.99)
    fig.tight_layout(); fig.savefig(os.environ.get("OUT","forward_star.png"),dpi=110,bbox_inches="tight"); print("wrote forward_star.png")
    np.savez(os.environ.get("OUT","forward_star.png").replace(".png","_stacks.npz"),**{f"{lab}_{k}":v for lab in labels for k,v in zip(("xd","pd","xm","pm"),out[lab])})

if __name__=="__main__": main()
