"""R3 stage 1: stamps and sparse order-1 bases for every source contributing to one SCA (or a window).

Point sources (L4 fluxfrac_radius_50 < 0.333"): STPSF GRISM1 stamp interpolated in wavelength between
NLAM nodes, pixel box applied in the operator. Extended: F158-coadd stamp, no re-boxing (see
FINDINGS R2). Each source -> for each of NB wavelength bins a sparse column over the canvas.
Cached as npz per source group. Memory: per-source canvas only; sparse storage (idx int32 + val float32).

Usage: source ../env.sh && WINDOW=1024 python r3_bases.py      (WINDOW=0 -> full SCA)
"""
import os, sys, time, numpy as np, asdf, glob, pandas as pd, pyarrow.parquet as pq
from scipy.ndimage import map_coordinates
from rdt import geometry as G
from roman_disperser.pipeline import load_sensitivities
from roman_disperser import paths
from roman_disperser.elements import GRISM
from rdt import forward_star as F

ROOT=F.ROOT; E=F.E; SCA=F.SCA; NX=4088; FINE=F.FINE; NAT=F.NAT; NATC=F.NATC
HX,HY=F.HX,F.HY
DLAM=44.0; DS=2.0; NLAM=8
ORDERS_FREE=os.environ.get("ORDERS_FREE","0,1,2").split(","); FREE_MAG=20.5
# Point-source (STPSF) stamps only for BRIGHT, unambiguous stars; everything else gets its coadd morphology.
# The L4 fluxfrac_radius_50<0.333" rule alone called 12 of 17 truth galaxies (r50=0.275") point-like -> 0.45 flux.
STAMPS=os.environ.get("STAMPS","stpsf"); ONLY_PSF=os.environ.get("ONLY_PSF","0")=="1"
PSF_MAGMAX=float(os.environ.get("PSF_MAGMAX","20.0")); PSF_R50MAX=float(os.environ.get("PSF_R50MAX","0.30"))
WINDOW=int(os.environ.get("WINDOW","1024")); OUT=os.environ.get("OUT",f"r3_bases_wfi{SCA:02d}_{'full' if WINDOW==0 else WINDOW}.npz")

def main():
    t0=time.time()
    src=pd.read_parquet(os.environ.get("SRC",f"r3_sources_{F.UNIT}.parquet"))
    # wavelength bins (same partition logic as solve_golden: ONE grid, split by index)
    wl_all=np.arange(1.00e4,1.93e4,DS)/1e4; nb=int(np.floor((wl_all[-1]-wl_all[0])*1e4/DLAM)); edges=wl_all[0]+np.arange(nb+1)*DLAM/1e4
    bin_of=np.clip(((wl_all-wl_all[0])*1e4/DLAM).astype(int),0,nb-1); wl_c=0.5*(edges[:-1]+edges[1:])
    sens=np.asarray(load_sensitivities(paths.sensitivity_dir(element=GRISM),SCA,wl_all,["1"])["1"],float)
    be=G.V08Backend(); ch=G.Chain(be,SCA,F.POINTING,order="1"); chains={o:G.Chain(be,SCA,F.POINTING,order=o) for o in ("0","1","2")}
    sens_o={o:np.asarray(load_sensitivities(paths.sensitivity_dir(element=GRISM),SCA,wl_all,[o])[o],float) for o in ("0","1","2")}
    # canvas
    if WINDOW: x0c,y0c,x1c,y1c=2044-WINDOW//2,2044-WINDOW//2,2044+WINDOW//2,2044+WINDOW//2
    else: x0c,y0c,x1c,y1c=0,0,NX,NX
    nyc,nxc=y1c-y0c,x1c-x0c
    # which sources touch the canvas (trace bbox)
    dx,dy=ch.shifts(2044.,2044.,wl_all); ylo,yhi=np.nanmin(dy),np.nanmax(dy); xlo,xhi=np.nanmin(dx),np.nanmax(dx)
    s=src[(src.ya+yhi>y0c+1-HY)&(src.ya+ylo<y1c+1+HY)&(src.xa+xhi>x0c+1-HX)&(src.xa+xlo<x1c+1+HX)].copy().reset_index(drop=True)
    print(f"canvas [{x0c}:{x1c},{y0c}:{y1c}], {len(s)} sources ({int(s.star.sum())} point-like); {nb} bins of {DLAM:.0f} A")
    # STPSF nodes for point sources
    lam_nodes=np.linspace(1.00,1.93,NLAM); P=[F.stpsf_stamp(l,SCA)[0] for l in lam_nodes]; gi=F.stpsf_stamp(lam_nodes[0],SCA)[1]; gj=F.stpsf_stamp(lam_nodes[0],SCA)[2]
    P0=[F.stpsf_stamp(l,SCA,filt="GRISM0")[0] for l in lam_nodes]      # order-0 PSF
    EMP=None
    if STAMPS=="empirical":
        # across-dispersion profile from the frame's own stars (data: box included once -> box=False in the operator);
        # along-dispersion from STPSF (row-integrated). Class by magnitude, band by wavelength; interpolate bands linearly.
        Zp=np.load(os.environ.get("EMPF",f"empirical_profiles_{F.UNIT}.npz")); EMP=dict(x=Zp["x"],prof=Zp["prof"],cls=Zp["class_edges"],bands=Zp["band_edges"])
        print(f"  empirical profiles: classes {EMP['cls'].tolist()}, bands {EMP['bands'].tolist()}")
    def emp_stamp(st_stpsf,lam,mag):
        """replace the across-x profile of a (row-integrated) STPSF stamp by the empirical one for (mag, lam)."""
        ci=int(np.clip(np.searchsorted(EMP["cls"][:,1],mag),0,len(EMP["cls"])-1)); bc=EMP["bands"].mean(1)
        k=int(np.clip(np.searchsorted(bc,lam)-1,0,len(bc)-2)); f=np.clip((lam-bc[k])/(bc[k+1]-bc[k]),0,1); p=(1-f)*EMP["prof"][ci,k]+f*EMP["prof"][ci,k+1]
        px=np.interp(gi,EMP["x"],p,left=0,right=0); px=np.clip(px,0,None); px/=px.sum()
        along=st_stpsf.sum(1); along/=along.sum()
        return along[:,None]*px[None,:]
    print(f"  STPSF stamps at {NLAM} nodes ({time.time()-t0:.0f}s)")
    affs={}
    cols_idx=[]; cols_val=[]; cols_src=[]; cols_bin=[]; kind=[]; footprint=[]
    ONLY=[int(v) for v in os.environ["IDS"].split(",")] if os.environ.get("IDS") else None; ONLY_KIND=os.environ.get("ONLY_KIND","")   # "psf": only the PSF-stamp sources (the GPU builder does the coadd ones)   # rebuild only these source ids (indices in the unit's source table)
    for i,q in s.iterrows():
        if ONLY is not None and i not in ONLY: kind.append("skip"); footprint.append(None); continue
        if ONLY_KIND=="psf" and not (q.star and 31.4-2.5*np.log10(max(q.segment_flux,1))<PSF_MAGMAX and float(q.get("fluxfrac_radius_50",0.0))<PSF_R50MAX): kind.append("skip"); footprint.append(None); continue
        xa,ya=float(q.xa),float(q.ya)
        # per-source canvas sub-box: trace bbox + stamp
        px,py=ch.trace_at(xa,ya,wl_all); g=np.isfinite(px)&np.isfinite(py)
        if g.sum()<10: kind.append("skip"); footprint.append(None); continue
        hy_box=int(np.clip(np.ceil(3*float(q.get('fluxfrac_radius_50',0.11))/NAT),6,20))
        bx0=int(np.floor(px[g].min()-1))-HX-1; bx1=int(np.ceil(px[g].max()-1))+HX+2; by0=int(np.floor(py[g].min()-1))-hy_box-1; by1=int(np.ceil(py[g].max()-1))+hy_box+2
        bx0,bx1=max(bx0,x0c),min(bx1,x1c); by0,by1=max(by0,y0c),min(by1,y1c)
        if bx1<=bx0 or by1<=by0: kind.append("skip"); footprint.append(None); continue
        ny,nx=by1-by0,bx1-bx0
        mag_q=31.4-2.5*np.log10(max(q.segment_flux,1))
        if q.star and mag_q<PSF_MAGMAX and float(q.get("fluxfrac_radius_50",0.0))<PSF_R50MAX:
            kind.append("psf")
            mag=31.4-2.5*np.log10(max(q.segment_flux,1)); orders=ORDERS_FREE if mag<FREE_MAG else ["1"]
            # per-order canvas sub-box: union of the orders' trace bboxes (order 0 sits ~1400 px below, order 2 ~1000 above)
            boxes=[]
            for o in orders:
                pxo,pyo=chains[o].trace_at(xa,ya,wl_all); go=np.isfinite(pxo)&np.isfinite(pyo)
                if go.sum()<10: continue
                boxes.append((int(np.floor(pxo[go].min()-1))-HX-1,int(np.ceil(pxo[go].max()-1))+HX+2,int(np.floor(pyo[go].min()-1))-HY-1,int(np.ceil(pyo[go].max()-1))+HY+2,o))
            for b in range(nb):
                sel=bin_of==b
                if not sel.any(): continue
                lc=wl_c[b]; k=np.clip(np.searchsorted(lam_nodes,lc)-1,0,NLAM-2); f=(lc-lam_nodes[k])/(lam_nodes[k+1]-lam_nodes[k])
                acc_i=[]; acc_v=[]
                for (ox0,ox1,oy0,oy1,o) in boxes:
                    ox0,ox1=max(ox0,x0c),min(ox1,x1c); oy0,oy1=max(oy0,y0c),min(oy1,y1c)
                    if ox1<=ox0 or oy1<=oy0: continue
                    st=(1-f)*(P0[k] if o=="0" else P[k])+f*(P0[k+1] if o=="0" else P[k+1]); use_box=True
                    if EMP is not None and o=="1": st=emp_stamp(st,lc,mag_q); use_box=False
                    m=F.render_trace(st,gi,gj,xa,ya,chains[o],wl_all[sel],sens_o[o][sel]*DS,ox0,oy0,oy1-oy0,ox1-ox0,box=use_box)
                    nz=np.flatnonzero(m.ravel()>1e-9*m.max()) if m.max()>0 else np.array([],int)
                    if nz.size==0: continue
                    yy,xx=np.unravel_index(nz,(oy1-oy0,ox1-ox0)); acc_i.append(((yy+oy0-y0c)*nxc+(xx+ox0-x0c)).astype(np.int32)); acc_v.append(m.ravel()[nz].astype(np.float32))
                if not acc_i: continue
                ii=np.concatenate(acc_i); vv=np.concatenate(acc_v)
                if len(acc_i)>1: ii,inv=np.unique(ii,return_inverse=True); vv=np.bincount(inv,weights=vv).astype(np.float32)
                cols_idx.append(ii); cols_val.append(vv); cols_src.append(i); cols_bin.append(b)
        elif ONLY_PSF:
            kind.append("skip"); footprint.append(None); continue
        else:
            kind.append("coadd")
            # choose the skycell in which the stamp is most interior; skip if none has >= 2*HX+8 px margin
            if "SCMAP" not in globals():
                globals()["SCMAP"]=[]
                for c in glob.glob(f"{ROOT}/r*/*_f158_cat.parquet"):
                    scn=c.split("_")[-3]
                    if any(scn==m_[0] for m_ in SCMAP): continue
                    md=pq.ParquetFile(c).schema_arrow.metadata; sr=md[b"roman.meta.wcsinfo.s_region"].decode()
                    v=np.array([float(t) for t in sr.replace("POLYGON ICRS","").split()]).reshape(-1,2); SCMAP.append((scn,v,c))
            best=None
            for scn,v,c in SCMAP:
                if not (v[:,0].min()<q.ra<v[:,0].max() and v[:,1].min()<q.dec<v[:,1].max()): continue
                if scn not in affs: affs[scn]=(F.CatAffine(c),c.replace("_cat.parquet","_coadd.asdf"))
                cx,cy=affs[scn][0].xy(q.ra,q.dec); mrg=min(cx,cy,4999-cx,4999-cy)
                if best is None or mrg>best[1]: best=(scn,mrg)
            if best is None or best[1]<2*HX*(NAT/NATC)+8: kind[-1]="skip"; footprint.append(None); continue
            sc=best[0]
            w,cf=affs[sc]
            # size-adaptive along-dispersion half-height: the fixed +-6 px captured 78 % of a galaxy's light vs 87 % of a
            # star's and explained the galaxies' 15 % flux deficit; use 3 x r50 (L4 fluxfrac_radius_50), clipped to 6..20 px
            hy=int(np.clip(np.ceil(3*float(q.get("fluxfrac_radius_50",0.11))/NAT),6,20))
            with asdf.open(cf,lazy_load=True,memmap=True,ignore_missing_extensions=True) as a_:
                st,gic,gjc=F.stamp_from_coadd(a_.tree["roman"]["data"],w,q.ra,q.dec,hy=hy,W=a_.tree["roman"]["weight"],E=a_.tree["roman"]["err"])
            if st.sum()<=0: kind[-1]="skip"; footprint.append(None); continue
            st/=st.sum()
            for b in range(nb):
                sel=bin_of==b
                m=F.render_trace(st,gic,gjc,xa,ya,ch,wl_all[sel],sens[sel]*DS,bx0,by0,ny,nx,box=False)
                nz=np.flatnonzero(m.ravel()>1e-9*m.max()) if m.max()>0 else np.array([],int)
                if nz.size==0: continue
                yy,xx=np.unravel_index(nz,(ny,nx)); cols_idx.append(((yy+by0-y0c)*nxc+(xx+bx0-x0c)).astype(np.int32)); cols_val.append(m.ravel()[nz].astype(np.float32)); cols_src.append(i); cols_bin.append(b)
        footprint.append((bx0,bx1,by0,by1))
        if (i+1)%25==0: print(f"  {i+1}/{len(s)} sources, {sum(len(c) for c in cols_idx)/1e6:.1f} M nnz, {time.time()-t0:.0f}s",flush=True)
    s["kind"]=kind
    np.savez_compressed(OUT, idx=np.array(cols_idx,dtype=object), val=np.array(cols_val,dtype=object), src=np.array(cols_src,np.int32), bin=np.array(cols_bin,np.int32),
                        wl_c=wl_c, edges=edges, canvas=np.array([x0c,y0c,x1c,y1c]), sources=s.to_records(index=False))
    print(f"wrote {OUT}: {len(cols_idx)} columns, {sum(len(c) for c in cols_idx)/1e6:.1f} M nnz, kinds {s.kind.value_counts().to_dict()}, {time.time()-t0:.0f}s")
if __name__=="__main__": main()
