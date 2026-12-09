#!/bin/bash
# One XMM-LSS unit (pass, SCA) end to end as a full-SCA window solve: sources -> profiles -> bases -> joint solve.
# usage: scripts/run_unit_full.sh <pass> <sca> [outdir]   (SIM=xmm; pointing read from the MODEL header)
set -e; P=$1; S=$2; TAG=p${P}_wfi$(printf %02d $S); OUT=${3:-xmm_out/$TAG}; mkdir -p $OUT
export SIM=xmm UNIT_E=994-hlwas-Feb26_XMM-LSS_GRISM_pointings_36_001.${P}.001.001.021.002 UNIT_SCA=$S STAMPS_FROM=truth COMPRESS=1
read UNIT_RA UNIT_DEC UNIT_ROLL < <(python -c "
from astropy.io import fits; import os; from rdt import config
h=fits.getheader(f'{config.XMM_ROOT}/out_model/{os.environ[\"UNIT_E\"]}/grism_{os.environ[\"UNIT_E\"]}_detSCA$(printf %02d $S).fits'); print(h['WFICENRA'],h['HIERARCH WFICENDEC'],h['WFICENPA'])")
export UNIT_RA UNIT_DEC UNIT_ROLL; echo "unit $TAG: pointing ($UNIT_RA, $UNIT_DEC, PA $UNIT_ROLL)"
[ -f r3_sources_$TAG.parquet ] || python -m rdt.xmm_sources
[ -f empirical_profiles_$TAG.npz ] || python -m rdt.empirical_profiles > /dev/null 2>&1
python - <<PY
import numpy as np, pandas as pd, os
S=pd.read_parquet("r3_sources_$TAG.parquet"); S["tier"]=np.where(S.mag<23,"free","fixed"); S["is_target"]=False
c=S[(~S.star)&(S.mag<21)&(S.xa>100)&(S.xa<3988)&(S.ya>400)&(S.ya<2500)].sort_values("mag"); t=int(c.index[0]); S.loc[t,"is_target"]=True; S.loc[t,"tier"]="free"
S.to_parquet("targets_win_$TAG""_$TAG.parquet")
pd.DataFrame([dict(id="$TAG",exposure=os.environ["UNIT_E"],sca=$S,roll=float(os.environ["UNIT_ROLL"]),unit="$TAG",x0=0,x1=4088,y0=0,y1=4088,n_px=4088*4088,n_sources=len(S),n_free=int((S.tier=="free").sum()),target_src=t,hy=8,frac_order1=1.0)]).to_parquet("$OUT/windows.parquet",index=False)
PY
CURV_HY=1 KEEP_BASES=1 OUTDIR=$OUT python -m rdt.targets_solve $OUT/windows.parquet $TAG > $OUT/solve.log 2>&1
grep -E "pass 2: cg 0|wrote" $OUT/solve.log | tail -2; echo "$TAG done"
