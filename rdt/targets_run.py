"""Targets mode, step 9: driver.  targets.csv (id, ra, dec) -> located -> windows -> per-target solve -> redshift -> products -> summary.
    source ../env.sh && python targets_run.py targets.csv [--stack ivar|median|nw3] [--force]
Skips targets whose product already exists (unless --force); failures are logged and do not stop the run.
"""
import os, sys, time, glob, subprocess, traceback, pandas as pd
from rdt import targets_locate as TL, targets_window as TW
def main():
    f=sys.argv[1]; force="--force" in sys.argv; stack=next((a.split("=")[1] for a in sys.argv if a.startswith("--stack=")),os.environ.get("STACK","ivar"))
    tag=os.path.basename(f).rsplit(".",1)[0]; t0=time.time()
    T=pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f); T["id"]=T["id"].astype(str)
    loc=f"{tag}_located.parquet"; win=f"{tag}_windows.parquet"
    if force or not os.path.exists(loc): L=TL.locate(T,TL.exposures()); L.to_parquet(loc,index=False); print(f"located: {len(L)} (target, exposure, SCA) rows for {T.id.nunique()} targets ({time.time()-t0:.0f}s)",flush=True)
    if force or not os.path.exists(win): TW.main(loc,win); print(f"windows done ({time.time()-t0:.0f}s)",flush=True)
    W=pd.read_parquet(win); ok=[]; failed=[]
    for tid in T.id:
        if (W[(W.id==tid)&(W.target_src>=0)]).empty: failed.append((tid,"no window with the target in the unit table")); continue
        if not force and os.path.exists(f"targets_out/{tid}/product.npz"): ok.append(tid); continue
        try:
            r=subprocess.run([sys.executable,"-m","rdt.targets_solve",win,tid],capture_output=True,text=True)
            if r.returncode: raise RuntimeError(r.stderr[-1500:])
            r=subprocess.run([sys.executable,"-m","rdt.targets_redshift",tid],capture_output=True,text=True)
            if r.returncode: raise RuntimeError(r.stderr[-1500:])
            env=dict(os.environ,STACK=stack); r=subprocess.run([sys.executable,"-m","rdt.targets_products",win,tid],env=env,capture_output=True,text=True)
            if r.returncode: raise RuntimeError(r.stderr[-1500:])
            if os.environ.get("KEEP_BASES","0")!="1":   # window bases are intermediate (~0.2 GB per window); products keep what they need
                for f in glob.glob(f"targets_out/{tid}/bases_*.npz*"): os.remove(f)
            ok.append(tid); print(f"  {tid} done ({time.time()-t0:.0f}s)",flush=True)
        except Exception as e: failed.append((tid,str(e)[-300:])); print(f"  {tid} FAILED: {str(e)[-300:]}",flush=True)
    print(f"done: {len(ok)} targets, {len(failed)} failed ({time.time()-t0:.0f}s)")
    for tid,msg in failed: print("  failed",tid,":",msg)
    if os.path.exists("targets_out/summary.parquet"): print(pd.read_parquet("targets_out/summary.parquet").to_string(index=False))
if __name__=="__main__": main()
