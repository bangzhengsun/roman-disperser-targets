"""Flat storage for forward-model bases (one column = one (source, bin), pixel indices + values).

Flat layout (new, fast): idx_flat int32, val_flat float32, ptr int64 (column k = [ptr[k], ptr[k+1])), src, bin,
sources, wl_c, canvas (x0,y0,x1,y1).  The legacy layout (object arrays idx/val) is read transparently.
    Z=load(path)      -> dict with idx_flat, val_flat, ptr, src, bin, sources, wl_c, canvas (+ any extra keys)
    columns(Z)        -> (idx list, val list) views, for code that wants per-column arrays
    save_flat(path, idx_list, val_list, src, bin, **extra)
    slice_canvas(Z, canvas, src_keep=None) -> flat bases restricted to a sub-canvas (pixel indices renumbered) and sources
"""
import numpy as np
def save_flat(path,idx_list,val_list,src,bin_,compressed=False,**extra):
    ptr=np.zeros(len(idx_list)+1,np.int64); ptr[1:]=np.cumsum([len(i) for i in idx_list])
    fi=np.concatenate(idx_list).astype(np.int32) if idx_list else np.zeros(0,np.int32); fv=np.concatenate(val_list).astype(np.float32) if val_list else np.zeros(0,np.float32)
    (np.savez_compressed if compressed else np.savez)(path,idx_flat=fi,val_flat=fv,ptr=ptr,src=np.asarray(src,np.int32),bin=np.asarray(bin_,np.int32),**extra)
def load(path):
    F=np.load(path,allow_pickle=True); Z={}
    if "idx_flat" in F.files:
        for k in F.files: Z[k]=F[k]
    else:   # legacy object arrays
        idx=F["idx"]; val=F["val"]; Z["ptr"]=np.zeros(len(idx)+1,np.int64); Z["ptr"][1:]=np.cumsum([len(i) for i in idx])
        Z["idx_flat"]=np.concatenate(list(idx)).astype(np.int32) if len(idx) else np.zeros(0,np.int32); Z["val_flat"]=np.concatenate(list(val)).astype(np.float32) if len(val) else np.zeros(0,np.float32)
        for k in F.files:
            if k not in ("idx","val"): Z[k]=F[k]
    return Z
def columns(Z):
    cuts=Z["ptr"][1:-1]; return np.split(Z["idx_flat"],cuts),np.split(Z["val_flat"],cuts)
def col_of_entry(Z):
    """column index for every flat entry"""
    n=np.diff(Z["ptr"]); return np.repeat(np.arange(len(n)),n)
def slice_canvas(Z,canvas,nx_full,src_keep=None):
    """restrict to pixels inside canvas=(x0,y0,x1,y1) of a full-width (nx_full) index space and renumber to the canvas;
    optionally keep only columns whose src is in src_keep (array of unit-source ids)"""
    x0,y0,x1,y1=canvas; nxc=x1-x0
    col=col_of_entry(Z); py,px=np.divmod(Z["idx_flat"].astype(np.int64),nx_full)
    keep=(px>=x0)&(px<x1)&(py>=y0)&(py<y1)
    if src_keep is not None: keep&=np.isin(Z["src"],src_keep)[col]
    newidx=((py-y0)*nxc+(px-x0))[keep].astype(np.int32); newval=Z["val_flat"][keep]; col=col[keep]
    cnt=np.bincount(col,minlength=len(Z["src"])); nz=cnt>0
    out=dict(Z); out["idx_flat"]=newidx; out["val_flat"]=newval; out["ptr"]=np.r_[0,np.cumsum(cnt[nz])]; out["src"]=Z["src"][nz]; out["bin"]=Z["bin"][nz]; out["canvas"]=np.array([x0,y0,x1,y1])
    return out
