"""Optional unit-level base cache for targets mode: full-SCA bases of a unit, rendered once on the GPU and stored flat
(compressed) in unit_bases/bases_unit_<tag>.npz; targets_solve then slices them per window instead of rendering.
    python targets_cache_units.py 1001_wfi05 [1002_wfi05 ...]      (tags as in targets_window; unit tables must exist)
Cost ~7 min and ~2 GB per unit; worth it when many targets fall on the same units.
"""
import os, sys, subprocess, time, pandas as pd
from rdt import targets_locate as TL
from rdt.targets_solve import ensure_profiles, PYGPU, NX, unit_tag
def main(tags):
    os.makedirs(os.environ.get("UNITCACHE_DIR","unit_bases"),exist_ok=True); ex=TL.exposures()
    for tag in tags:
        out=f"{os.environ.get('UNITCACHE_DIR','unit_bases')}/bases_unit_{tag}.npz"
        if os.path.exists(out): print(tag,"cached"); continue
        Eid=[e for e in ex if unit_tag(e,int(tag[-2:]))==tag][0]; roll=float(ex[Eid][0]); sca=int(tag[-2:]); t0=time.time()
        src=f"r3_sources_{tag}.parquet"
        if not os.path.exists(src): raise SystemExit(f"{src} missing: run targets_window first (it builds the unit tables)")
        S=pd.read_parquet(src); S=S.assign(unit_src=S.index.values); tmp=f"{src}.tmp{os.getpid()}.parquet"; S.to_parquet(tmp)
        empf=ensure_profiles(Eid,sca,roll,tag)
        env=dict(os.environ,UNIT_E=Eid,UNIT_SCA=str(sca),UNIT_ROLL=str(roll),SRC=tmp,EMPF=empf,OUT=out,COMPRESS="1",XLA_PYTHON_CLIENT_PREALLOCATE="false"); env.pop("CANVAS",None)
        r=subprocess.run([PYGPU,"-m","rdt.r3_bases_gpu"],env=env,capture_output=True,text=True); os.remove(tmp)
        if r.returncode or not os.path.exists(out): raise RuntimeError(r.stderr[-2000:])
        print(f"{tag}: cached ({time.time()-t0:.0f}s, {os.path.getsize(out)/2**30:.2f} GB)",flush=True)
if __name__=="__main__": main(sys.argv[1:])
