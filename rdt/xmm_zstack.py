"""Redshifts on multi-roll stacked spectra (xmm_stack.py output) with both methods, compared with z_true.
    python xmm_zstack.py <stack.npz>   -> <stack>_z.csv and <stack>_z.png
Uses flux_joint/err_joint (inverse-variance mean of the per-unit joint fits) as the primary spectrum; the matched-filter
stack (flux_stack/err_stack) as the alternative; Euclid method (zeuclid.measure) and the chi2 scan (zfit.fit_z_full).
"""
import sys, numpy as np, pandas as pd
from rdt import zeuclid as ZE, zfit
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
f=sys.argv[1]; Z=np.load(f,allow_pickle=True); T=pd.read_parquet(f.replace(".npz","_summary.parquet")); wl=Z["wl_um"]*1e4
rows=[]
for k,cat in enumerate(Z["catalog_index"]):
    q=T.iloc[k]
    if q.star: continue
    hy=float(np.clip(np.ceil(3*q.re/0.11),6,20)); sg=(2*hy/4)/2/2.45; r=dict(catalog_index=int(cat),mag=q.mag,z_true=q.z_true,n_units=int(q.n_units))
    for name,fl,er in [("opt",Z["flux_opt"][k],Z["err_opt"][k]),("box",Z["flux_box"][k],Z["err_box"][k])]:
        fl=fl.astype(float); er=er.astype(float)
        if np.isfinite(fl).sum()<40: continue
        e=ZE.measure(wl,fl,er,sg); z_e=e["z_rule"] if e["z_rule"] is not None else e["z"]; r[f"ze_{name}"]=z_e; r[f"qe_{name}"]=e["quality"]; r[f"nle_{name}"]=e["n_lines_sn3"]
        c=zfit.fit_z_full(wl,fl,er,re_arcsec=float(q.re)); q_="secure" if (c["dchi2"]>50 and (not np.isfinite(c["dchi2_second"]) or c["dchi2"]-c["dchi2_second"]>16)) else ("tentative" if c["dchi2"]>25 else "none"); r[f"zc_{name}"]=c["z"]; r[f"qc_{name}"]=q_; r[f"dchi2_{name}"]=c["dchi2"]
    rows.append(r)
R=pd.DataFrame(rows); R.to_csv(f.replace(".npz","_z.csv"),index=False)
def rep(zc,qc,label):
    ok=((R[zc]-R.z_true)/(1+R.z_true)).abs()<0.005
    for q in ["secure","tentative"]:
        s=R[qc]==q; print(f"  {label:22s} {q:9s}: n {int(s.sum()):4d}, right {int((s&ok).sum()):4d}, purity {100*(s&ok).sum()/max(s.sum(),1):5.1f}%")
    s=R[qc].isin(["secure","tentative"]); print(f"  {label:22s} both     : n {int(s.sum()):4d}, purity {100*(s&ok).sum()/max(s.sum(),1):5.1f}%, completeness of H<23 {100*(s&ok).sum()/len(R):4.1f}%")
print(f"{len(R)} galaxies, {str(Z['stack'])} stack over up to {R.n_units.max()} units")
for sp in ["opt","box"]:
    if f"ze_{sp}" in R: rep(f"ze_{sp}",f"qe_{sp}",f"Euclid method ({sp})"); rep(f"zc_{sp}",f"qc_{sp}",f"chi2 scan ({sp})")
fig,axs=plt.subplots(1,2,figsize=(14,6))
for a,(zc,qc,t) in zip(axs,[("ze_opt","qe_opt","Euclid method"),("zc_opt","qc_opt","χ² scan (Hα-first)")]):
    for q,c,m in [("secure","C3","o"),("tentative","C0","s")]:
        s=R[R[qc]==q]; ok=((s[zc]-s.z_true)/(1+s.z_true)).abs()<0.005; a.scatter(s.z_true,s[zc],s=14,c=c,marker=m,alpha=.7,label=f"{q}: {len(s)}, purity {100*ok.mean() if len(s) else 0:.0f}%")
    a.plot([0,3.2],[0,3.2],"k-",lw=.5); a.set_xlabel("z_true"); a.set_ylabel("z measured"); a.set_title(f"{t}, {str(Z['stack'])} stack, SCA05 × 18 passes",fontsize=11,loc="left"); a.legend(fontsize=9)
plt.tight_layout(); plt.savefig(f.replace(".npz","_z.png"),dpi=80); print("wrote",f.replace(".npz","_z.png"))
