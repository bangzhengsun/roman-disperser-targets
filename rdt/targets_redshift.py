"""Targets mode, step 8b: redshift from the joint-solve spectrum (flux + per-bin error) of each target.
    python targets_redshift.py m205 [m762 ...]        (env TOUT=targets_out, ZFERR=0.02, SL=25)
Writes targets_out/<id>/redshift.json: z, dchi2 (line detection), hyp (Ha | OIII), dchi2_alt (other hypothesis),
dchi2_second (next peak, |dz|>0.02), line fluxes at z, quality: secure (dchi2>50 and beats the next peak by >16),
tentative (dchi2>25), none.  Stars (L4 flag) are fitted too but marked star=True.
"""
import os, sys, json, numpy as np, pandas as pd
from rdt import zfit
TOUT=os.environ.get("TOUT","targets_out")
def quality(r):
    if r["dchi2"]>50 and (not np.isfinite(r["dchi2_second"]) or r["dchi2"]-r["dchi2_second"]>16): return "secure"
    if r["dchi2"]>25: return "tentative"
    return "none"
def redshift(tid):
    d=f"{TOUT}/{tid}"; J=np.load(f"{d}/joint.npz",allow_pickle=True); MS=pd.DataFrame.from_records(J["sources"]); tm=int(np.flatnonzero(MS.is_target.values)[0])
    wl=J["wl_c"]*1e4; f=np.asarray(J["spec_free"].item()[str(tm)],float); e=np.asarray(J["err_free"].item()[str(tm)],float)
    r=zfit.fit_z_full(wl,f,e,re_arcsec=float(MS.loc[tm].fluxfrac_radius_50)); r["quality"]=quality(r); r["star"]=bool(MS.loc[tm].star); r["id"]=tid
    json.dump(r,open(f"{d}/redshift.json","w"),indent=1); return r
if __name__=="__main__":
    rows=[redshift(t) for t in sys.argv[1:]]
    for r in rows: print(f"{r['id']}: z={r['z']:.4f} ({r['hyp']}) dchi2={r['dchi2']:.0f} alt={r['dchi2_alt']:.0f} second={r['dchi2_second']:.0f} lines={ {k:f'{v:.2e}' for k,v in r['lines'].items()} } {r['quality']}{' star' if r['star'] else ''}")
