"""R5 stage 0: the source list of one unit (exposure, SCA, roll) — every L4 source whose order-1 trace
touches the SCA (anchor via the V08 optical model with the unit's pointing; 20-px pad).

Same selection as the inline builder that made r3_sources_wfi05_exp001.parquet (R3), now per unit:
    UNIT_E=r0001601001001001003_0001 UNIT_SCA=13 UNIT_ROLL=170 python r5_sources.py
writes r3_sources_<roll>_wfi<SCA>.parquet (columns ra, dec, segment_flux, fluxfrac_radius_50, segment_area,
semimajor, mag, star, xa, ya, on_sca).
"""
import os, numpy as np, glob, re, pyarrow.parquet as pq, pandas as pd, asdf
from rdt import geometry as G, forward_star as F
ROOT=F.ROOT; E=F.E; SCA=F.SCA; NX=4088

def main():
    if F.SIM=="flight":   # one catalogue for the field, star flag from the catalogue itself
        from rdt import flight
        L=flight.catalog(); L["mag"]=31.4-2.5*np.log10(L.segment_flux.clip(1)); L["star"]=L["star"].astype(bool)
        L=L[L.mag<float(os.environ.get("CAT_MAGLIM","25"))].reset_index(drop=True)
    else:
        seen={}
        for c in glob.glob(f"{ROOT}/r*/*_f158_cat.parquet"): seen.setdefault(re.search(r"(010p00x\d+y\d+)",c).group(1),c)
        L=pd.concat([pq.read_table(c,columns=["ra","dec","segment_flux","fluxfrac_radius_50","segment_area","semimajor"]).to_pandas() for c in seen.values()],ignore_index=True)
        L["mag"]=31.4-2.5*np.log10(L.segment_flux.clip(1)); L["star"]=L.fluxfrac_radius_50<0.333
    be=G.Backend(); ch=G.Chain(be,SCA,F.POINTING,order="1")
    with asdf.open(F.l2_path(E,SCA),lazy_load=True,memmap=True,ignore_missing_extensions=True) as af:
        m=af.tree["roman"]["meta"]; v=np.array(re.findall(r"[-+]?\d+\.\d+",m["wcsinfo"]["s_region"]),float).reshape(-1,2)
        roll_ref=float(m["wcsinfo"]["roll_ref"])
    if F.SIM!="flight" and abs(((roll_ref-F.ROLL)+180)%360-180)>0.01: raise SystemExit(f"UNIT_ROLL={F.ROLL} but the L2 roll_ref is {roll_ref:.3f}")
    pad=0.05; b=L[(L.ra>v[:,0].min()-pad)&(L.ra<v[:,0].max()+pad)&(L.dec>v[:,1].min()-pad)&(L.dec<v[:,1].max()+pad)].copy()
    xa,ya=ch.anchor(b.ra.values,b.dec.values); b["xa"]=xa; b["ya"]=ya
    dx,dy=ch.shifts(2044.,2044.,np.linspace(1.0,1.93,50)); ylo,yhi=np.nanmin(dy),np.nanmax(dy); xlo,xhi=np.nanmin(dx),np.nanmax(dx)
    on=(b.ya+yhi>1-20)&(b.ya+ylo<NX+20)&(b.xa+xhi>1-20)&(b.xa+xlo<NX+20)
    c=b[on].copy(); c["on_sca"]=(c.xa>=1)&(c.xa<=NX)&(c.ya>=1)&(c.ya<=NX)
    out=f"r3_sources_{F.UNIT}.parquet"; c.to_parquet(out,index=False)
    print(f"unit {F.UNIT} (roll_ref {roll_ref:.1f}): order-1 trace dy {ylo:+.0f}..{yhi:+.0f}, dx {xlo:+.0f}..{xhi:+.0f}; {len(c)} sources touch the SCA "
          f"(anchor on SCA {int(c.on_sca.sum())}, off-SCA {int((~c.on_sca).sum())}); free (<20.5) {int((c.mag<20.5).sum())}, <23 {int((c.mag<23).sum())} -> {out}")
if __name__=="__main__": main()
