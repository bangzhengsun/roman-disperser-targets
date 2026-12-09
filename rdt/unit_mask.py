"""Base pixel mask of one unit (exposure, SCA), extracted from r3_solve: DQ (with DQ_IGNORE_BITS), persistence compact
clusters from the romanisim block, SATURATED-blob dilation, finite data/err, and the extreme-pixel pre-flag against a
local sky. Returns (data, err, base_good) as flat float64/bool arrays over the full 4088^2 canvas."""
import os, numpy as np, asdf
NX=4088
def base_mask(ROOT,E,SCA):
    x0c,y0c,x1c,y1c=0,0,NX,NX; ny,nx=NX,NX
    with asdf.open(__import__("rdt.forward_star",fromlist=["l2_path"]).l2_path(E,SCA,ROOT),lazy_load=True,memmap=True,ignore_missing_extensions=True) as af:
        r=af.tree["roman"]; d=np.asarray(r["data"][y0c:y1c,x0c:x1c],np.float64).ravel(); e=np.asarray(r["err"][y0c:y1c,x0c:x1c],np.float64).ravel(); dq=np.asarray(r["dq"][y0c:y1c,x0c:x1c]).ravel()
        # Persistence: real data carry romancal's PERSISTENCE bit (32); this simulation does not set it, but the
        # romanisim block lists the affected pixels (SIMULATION-ONLY metadata). Diffuse persistence blobs from a
        # previous exposure's saturated stars are in no catalogue and must be excluded.
        pers=np.zeros(NX*NX,bool)
        try:
            pidx=np.asarray(af.tree["romanisim"]["persistence"]["index"]); pers[pidx[(pidx>=0)&(pidx<NX*NX)]]=True
        except Exception: pass
    from scipy.ndimage import binary_dilation as _bd, label as _lab
    # the block is mostly scattered single pixels (dilating those blankets the frame: 29 % of a window);
    # only connected clusters >= PERS_MIN px are the diffuse blobs that need masking
    PERS_MIN=50; PERS_ASPECT=float(os.environ.get("PERS_ASPECT","3.0")); pers=pers.reshape(NX,NX)
    if pers.any():
        # the list also contains the brightest TRACES themselves (an earlier exposure's bright trace on the same pixels):
        # a cluster rule by size alone swallowed every bright star (100 % of their column flux masked, 15 bins left).
        # Keep only compact clusters (bbox aspect < PERS_ASPECT): the diffuse blobs are ~130x130, traces ~880x10.
        from scipy.ndimage import find_objects as _fo
        lb,nl=_lab(pers); sz=np.bincount(lb.ravel()); keep=[]
        for k,sl in enumerate(_fo(lb)):
            if sl is None or sz[k+1]<PERS_MIN: continue
            h,w_=sl[0].stop-sl[0].start,sl[1].stop-sl[1].start
            if max(h,w_)/max(min(h,w_),1)<PERS_ASPECT: keep.append(k+1)
        print(f"persistence clusters >= {PERS_MIN} px: {int((sz[1:]>=PERS_MIN).sum())}, of which compact (aspect < {PERS_ASPECT}): {len(keep)}")
        pers=np.isin(lb,keep); pers=_bd(pers,iterations=12) if pers.any() else pers
    pers=pers[y0c:y1c,x0c:x1c].ravel()
    dq=dq|np.where(pers,32,0).astype(dq.dtype)
    print(f"persistence px in canvas (romanisim block, +12 px margin): {int(pers.sum())}")
    # DQ: exclude any flagged pixel, and DILATE saturated/jump regions by SAT_DILATE px: saturated bright stars
    # (several are in neither catalogue) have unflagged wings of tens of counts/s that no source can absorb
    from scipy.ndimage import binary_dilation, label
    # JUMP_DET (bit 2) is scattered over the whole frame (cosmic-ray-like): a plain bad pixel, never dilated.
    # Only SATURATED (bit 1) blobs of >= SAT_MIN px get a SAT_DILATE-px margin (their unflagged wings).
    SAT_DILATE=int(os.environ.get("SAT_DILATE","30")); SAT_MIN=20; sat=((dq&2)>0).reshape(ny,nx); lab_,nlab=label(sat); sizes=np.bincount(lab_.ravel())
    bigsat=np.isin(lab_,np.flatnonzero(sizes>=SAT_MIN)[1:]) if nlab else sat
    satj=(binary_dilation(bigsat,iterations=SAT_DILATE) if (bigsat.any() and SAT_DILATE>0) else bigsat).ravel()
    print(f"saturated px {int(sat.sum())} in {nlab} blobs, {int(bigsat.sum())} in blobs >= {SAT_MIN} px -> {int(satj.sum())} px excluded after {SAT_DILATE}-px dilation")
    DQ_IGNORE=int(os.environ.get("DQ_IGNORE_BITS","0"))   # DQ bits to IGNORE (treat as good), e.g. 4|(1<<20) = JUMP_DET + NO_LIN_CORR
    base_good=((dq&np.uint32((~DQ_IGNORE)&0xFFFFFFFF))==0)&~satj&np.isfinite(d)&np.isfinite(e)&(e>0)
    if DQ_IGNORE: print(f"ignoring DQ bits {DQ_IGNORE}: good px {base_good.mean()*100:.2f}%")
    # the frame carries unflagged extreme pixels (to +-1e6, DQ==0); they corrupt the first solve and, through
    # the model, drag whole trace regions over the clip threshold -> pre-flag them against a robust local sky
    from scipy.ndimage import median_filter
    sky=median_filter(np.where(base_good,d,np.nan).reshape(ny,nx)[::4,::4],size=9,mode="nearest"); sky=np.repeat(np.repeat(sky,4,0),4,1)[:ny,:nx].ravel()
    noise=np.nanmedian(e[base_good]); extreme=base_good&((d-sky<-8*noise)|(d-sky>2000*noise)); base_good&=~extreme
    print(f"pre-flagged {extreme.sum()} extreme pixels (< -8 sigma or > 2000 sigma above the local sky)")
    return d,e,base_good
