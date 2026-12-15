"""XMM sims: the source table of one unit (pointing, SCA) from the truth catalogue, in the columns the pipeline expects.

Rows = the simulator's own order-1 source list for the SCA (out_model/<E>/grism_<E>_sources.parquet, order "1"), joined to
catalogs/metadata.parquet by catalog_index (row index). Columns: ra, dec, segment_flux (so that mag = 31.4 - 2.5 log10),
fluxfrac_radius_50 (= half_light_radius; 0.1" for stars), segment_area, semimajor (dummies), mag, star, xa, ya (our optical-model
anchor; equals xsca/ysca to 1e-4 px), on_sca, plus truth: catalog_index, z_obs, n, pa, ba, re, hp_uniq, hp_row, sed_index.
    SIM=xmm UNIT_E=<pointing> UNIT_SCA=5 UNIT_ROLL=56.5 UNIT_RA=36.00418 UNIT_DEC=-4.627312 python xmm_sources.py
    env MAGCUT (default 25.5): sources fainter than this are dropped (H 25.5-27 is 60 % of the rows at < 1e-3 of the sky).
"""
from rdt import config
import os, numpy as np, pandas as pd, pyarrow.parquet as pq
import jax; jax.config.update("jax_enable_x64", True)
from rdt import geometry as G, forward_star as F
CAT=config.XMM_CAT
MAGCUT=float(os.environ.get("MAGCUT","25.5")); NX=4088
def main():
    E,SCA=F.E,F.SCA; S=pq.read_table(f"{F.ROOT}/out_model/{E}/grism_{E}_sources.parquet").to_pandas()
    S=S[S.sca==SCA].copy(); has={o:set(S[S.order==o].catalog_index) for o in ("0","1","2")}
    # union of the simulator's order-0/1/2 lists (a bright star whose order 1 is off the SCA still puts its zeroth order on it)
    S=S.drop_duplicates("catalog_index").copy(); idx=S.catalog_index.values
    on0=np.isin(idx,list(has["0"])); on1=np.isin(idx,list(has["1"])); on2=np.isin(idx,list(has["2"]))
    M=pq.read_table(CAT,columns=["type","n","half_light_radius","pa","ba","z_obs","hp_uniq","hp_row","sed_index","flux_scale"]).to_pandas().iloc[idx].reset_index(drop=True)
    S=S.reset_index(drop=True); star=(M.type=="PSF").values
    out=pd.DataFrame(dict(ra=S.ra.values,dec=S.dec.values,segment_flux=10**(31.4/2.5)*S.F158.values,fluxfrac_radius_50=np.where(star,0.1,M.half_light_radius.values),
        segment_area=np.where(star,10.0,np.pi*(M.half_light_radius.values/0.055)**2),semimajor=np.where(star,1.0,M.half_light_radius.values/0.055),star=star,
        catalog_index=idx,z_obs=M.z_obs.values,n=np.where(star,0.0,M.n.values),pa=M.pa.values,ba=M.ba.values,re=np.where(star,0.0,M.half_light_radius.values),
        hp_uniq=M.hp_uniq.values,hp_row=M.hp_row.values,sed_index=M.sed_index.values,flux_scale=M.flux_scale.values,on_order0=on0,on_order1=on1,on_order2=on2))
    out["mag"]=31.4-2.5*np.log10(out.segment_flux.clip(1e-30))
    be=G.Backend(); ch=G.Chain(be,SCA,F.POINTING,order="1"); xa,ya=ch.anchor(out.ra.values,out.dec.values); out["xa"]=xa; out["ya"]=ya
    d=np.hypot(xa-S.xsca.values,ya-S.ysca.values); print(f"anchor vs simulator xsca/ysca: max {np.nanmax(d):.2e} px")
    out["on_sca"]=(out.xa>=1)&(out.xa<=NX)&(out.ya>=1)&(out.ya<=NX)
    n0=len(out); keep=(out.mag<=MAGCUT)&(out.on_order1|(out.star&(out.mag<20.5)))   # orders 0/2 are rendered for bright stars only
    out=out[keep].reset_index(drop=True)
    f=f"r3_sources_{F.UNIT}.parquet"; out.to_parquet(f,index=False)
    print(f"unit {F.UNIT}: {n0} sources in the simulator's order-0/1/2 lists ({int((~out.on_order1).sum())} kept with order 1 off the SCA), {len(out)} with mag <= {MAGCUT} ({int(out.star.sum())} stars); free (<23) {int((out.mag<23).sum())}, <20.5 {int((out.mag<20.5).sum())} -> {f}")
if __name__=="__main__": main()
