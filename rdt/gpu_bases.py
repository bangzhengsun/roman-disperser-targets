"""Batched (GPU) rendering of the per-source, per-bin basis columns — the coadd-stamp path of r3_bases.render_trace.

Same arithmetic as forward_star.render_trace with box=False: bilinear along y, nearest 1/FINE bin across x, point-sample
the centre sub-bin x FINE.  A batch holds sources of one stamp-height class (nj = 2*hy+1 rows, ni = 2*HX*FINE+1 fine
columns).  For each source and each wavelength bin the output is a small dense patch (nrow x nxf) placed at
(y0[s,b], xf0[s]) in the fine canvas; the caller thresholds and compacts it into sparse columns on the host.

Positions are computed in float64 (the nearest-bin assignment must not flip), accumulation in float32.
    patches = render_class(stamps, gj, gi, xa, ya, dx, dy, sens, bin_of, nb)     # jax arrays on the default device
"""
import os, numpy as np
import jax; jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
FINE=3; PIX_ORIGIN=1
def _pad_rows(nj,nwl_per_bin_max,dy_span): return nj+int(np.ceil(dy_span))+3

def make_plan(xa,ya,dx,dy,bin_of,nb,nj,hx_fine):
    """Host-side geometry per source: fine-canvas x origin, per-bin row origins, and the padded patch size.
    dx,dy: (ns,nwl) float64 shifts for all wavelength samples; bin_of: (nwl,) bin index of each sample."""
    ns,nwl=dx.shape
    xf0=np.floor((xa[:,None]-PIX_ORIGIN+dx-hx_fine/FINE).min(1)*FINE).astype(np.int64)-2          # fine-canvas origin per source (0-indexed detector px * FINE)
    nxf=int(np.ceil((dx.max(1)-dx.min(1)).max()*FINE))+2*hx_fine+8                                  # fine columns per source patch (class-wide)
    # per bin: along-dispersion origin = floor(min over the bin's samples of ya-1+gj_min+dy) - 1
    y0=np.full((ns,nb),0,np.int64); span=0.0
    for b in range(nb):
        sel=bin_of==b
        if not sel.any(): continue
        yb=ya[:,None]-PIX_ORIGIN+dy[:,sel]; y0[:,b]=np.floor(yb.min(1)).astype(np.int64)-(nj//2)-1; span=max(span,float((yb.max(1)-yb.min(1)).max()))
    nrow=nj+int(np.ceil(span))+4
    return xf0,nxf,y0,nrow

def _render_bin(stamps,gj,gi,xa,ya,dxb,dyb,wb,xf0,y0b,nrow,nxf):
    """one bin, all sources of the batch. stamps (ns,nj,ni); dxb,dyb,wb (ns,nw); returns (ns,nrow,nxf) float32"""
    ns,nj,ni=stamps.shape; nw=dxb.shape[1]
    # across: fine bin index of every (source, wl, i)
    xi=(xa[:,None,None]-PIX_ORIGIN)+gi[None,None,:]+dxb[:,:,None]                              # (ns,nw,ni) detector px, 0-indexed
    xb=jnp.floor((xi+0.5)*FINE).astype(jnp.int32)-xf0[:,None,None]                               # fine column in the patch
    # along: row position of every (source, wl, j)
    yy=(ya[:,None,None]-PIX_ORIGIN)+gj[None,None,:]+dyb[:,:,None]                                # (ns,nw,nj)
    yf=jnp.floor(yy); fy=(yy-yf).astype(jnp.float32); yi=yf.astype(jnp.int32)-y0b[:,None,None]
    val=(wb[:,:,None,None]*stamps[:,None,:,:]).astype(jnp.float32)                                  # (ns,nw,nj,ni)
    out=jnp.zeros((ns,nrow,nxf),jnp.float32)
    s_idx=jnp.arange(ns)[:,None,None,None]
    xb4=jnp.broadcast_to(xb[:,:,None,:],val.shape)
    for ddy,wy in ((0,1-fy),(1,fy)):
        yi4=jnp.broadcast_to((yi+ddy)[:,:,:,None],val.shape); v=val*wy[:,:,:,None]
        ok=(yi4>=0)&(yi4<nrow)&(xb4>=0)&(xb4<nxf)
        out=out.at[jnp.broadcast_to(s_idx,val.shape),jnp.where(ok,yi4,0),jnp.where(ok,xb4,0)].add(jnp.where(ok,v,0.0))
    return out
render_bin=jax.jit(_render_bin,static_argnames=("nrow","nxf"))

def render_class(stamps,gj,gi,xa,ya,dx,dy,sens,bin_of,nb,plan=None):
    """stamps (ns,nj,ni) unit-sum; dx,dy,sens (ns,nwl) or sens (nwl,); returns dict b -> (ns,nrow,nxf) numpy float32 patches
    in the FINE canvas (point-sampled centre sub-bin x FINE is applied by the caller via compact_patch)."""
    ns,nj,ni=stamps.shape; hx_fine=(ni-1)//2
    if plan is None: plan=make_plan(xa,ya,dx,dy,bin_of,nb,nj,hx_fine)
    xf0,nxf,y0,nrow=plan
    sens=np.broadcast_to(sens,dx.shape)
    st=jnp.asarray(stamps,jnp.float32); gjj=jnp.asarray(gj,jnp.float64); gii=jnp.asarray(gi,jnp.float64); xaj=jnp.asarray(xa,jnp.float64); yaj=jnp.asarray(ya,jnp.float64); xf0j=jnp.asarray(xf0,jnp.int32)
    out={}
    for b in range(nb):
        sel=np.flatnonzero(bin_of==b)
        if sel.size==0: continue
        patch=render_bin(st,gjj,gii,xaj,yaj,jnp.asarray(dx[:,sel],jnp.float64),jnp.asarray(dy[:,sel],jnp.float64),jnp.asarray(sens[:,sel],jnp.float32),xf0j,jnp.asarray(y0[:,b],jnp.int32),nrow=int(nrow),nxf=int(nxf))
        out[b]=np.asarray(patch)
    return out,plan

def compact_patch(patch,xf0_s,y0_sb,canvas,nxc,thresh=1e-9,box=False):
    """one (nrow,nxf) fine patch -> sparse column over the canvas. box=False: point-sample the centre sub-bin x FINE
    (stamp already pixel-integrated); box=True: sum the FINE sub-bins of each detector px (pixel box applied here).
    canvas=(x0c,y0c,x1c,y1c). Returns (idx int32, val float32) as in r3_bases."""
    x0c,y0c,x1c,y1c=canvas; nrow,nxf=patch.shape
    f=np.arange(nxf)+xf0_s; px=(f//FINE)
    if box:
        pxs,inv=np.unique(px,return_inverse=True); m=np.zeros((nrow,len(pxs)),patch.dtype)
        np.add.at(m.T,inv,patch.T)
    else:
        centre=(f%FINE)==(FINE//2); m=patch[:,centre]*FINE; pxs=px[centre]
    if m.size==0 or m.max()<=0: return np.array([],np.int32),np.array([],np.float32)
    nz=np.flatnonzero(m.ravel()>thresh*m.max())
    if nz.size==0: return np.array([],np.int32),np.array([],np.float32)
    yy,xx=np.unravel_index(nz,m.shape); Y=yy+y0_sb; X=pxs[xx]
    ok=(Y>=y0c)&(Y<y1c)&(X>=x0c)&(X<x1c); Y=Y[ok]; X=X[ok]
    return ((Y-y0c)*nxc+(X-x0c)).astype(np.int32), m.ravel()[nz][ok].astype(np.float32)

def render_class_varstamp(stamp_of_bin,nj,ni,gj,gi,xa,ya,dx,dy,sens,bin_of,nb,plan=None):
    """like render_class but the stamp differs per bin: stamp_of_bin(b) -> (ns,nj,ni) numpy (PSF nodes interpolated at the bin)."""
    ns=len(xa); hx_fine=(ni-1)//2
    if plan is None: plan=make_plan(xa,ya,dx,dy,bin_of,nb,nj,hx_fine)
    xf0,nxf,y0,nrow=plan; sens=np.broadcast_to(sens,dx.shape)
    gjj=jnp.asarray(gj,jnp.float64); gii=jnp.asarray(gi,jnp.float64); xaj=jnp.asarray(xa,jnp.float64); yaj=jnp.asarray(ya,jnp.float64); xf0j=jnp.asarray(xf0,jnp.int32)
    out={}
    for b in range(nb):
        sel=np.flatnonzero(bin_of==b)
        if sel.size==0: continue
        st=jnp.asarray(stamp_of_bin(b),jnp.float32)
        out[b]=np.asarray(render_bin(st,gjj,gii,xaj,yaj,jnp.asarray(dx[:,sel],jnp.float64),jnp.asarray(dy[:,sel],jnp.float64),jnp.asarray(sens[:,sel],jnp.float32),xf0j,jnp.asarray(y0[:,b],jnp.int32),nrow=int(nrow),nxf=int(nxf)))
    return out,plan
