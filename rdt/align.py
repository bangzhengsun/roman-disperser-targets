"""Flight data: astrometric alignment of every unit (exposure, SCA) to the optical model.

With the header pointing the flight model (poly) misses the order-1 traces by ~1 px and v0.8 by tens of pixels,
differently on each SCA. This module measures, for bright isolated stars of the catalogue, where the order-1 trace really is:

    dx  across the dispersion: centroid of the median cross-dispersion profile of the rectified trace (~0.1 px)
    dy  along the dispersion : the sharp blue cut-on of the bandpass, located as the maximum of the smoothed gradient,
                               against the same maximum of the model sensitivity curve mapped through the trace; the red
                               cut-off (weaker, detected on the brighter stars) is averaged in when it agrees (EDGE_TOL px)

and fits, per unit, the *effective pointing* (ra, dec, PA) for which the model's anchor positions of those stars move
by the measured (dx, dy). Everything downstream evaluates the model with that pointing (``flight.unit_pointing``), so
the trace shape and the dispersion solution of the model are kept and only the rigid placement is corrected.
Units with fewer than NMIN_FULL stars take the PA offset (and, with no star at all, the whole offset) from the same
SCA in the other exposures, expressed in the frame that rotates with the PA.

    python -m rdt.align [measure|fit|all] [--nproc 6] [--exposures E1,E2,...]
writes align_stars.parquet (one row per star measurement) and align.parquet (one row per unit) in the work directory.
Env (defaults for the poly model / for v0.8): ALIGN_DY0 (1 / 0; 1 keeps the model's along-dispersion placement and fits only the shift across), ALIGN_MAG (15.5,19.5), ALIGN_MAG_EDGE (18.7: faintest star used for dy), ALIGN_SEARCH (30 / 90 px across),
ALIGN_SEARCH_Y (20 / 130 px along), EDGE_TOL (6 px), NMIN_FULL (4).
"""
import os, sys, time, warnings
import numpy as np, pandas as pd

MAG_LO, MAG_HI = [float(v) for v in os.environ.get("ALIGN_MAG", "15.5,19.5").split(",")]
MAG_EDGE = float(os.environ.get("ALIGN_MAG_EDGE", "18.7"))
EDGE_TOL = float(os.environ.get("EDGE_TOL", "6")); NMIN_FULL = int(os.environ.get("NMIN_FULL", "4"))
from rdt import geometry as _G
_POLY = _G.backend_name() != "v0.8"     # the flight model is already good to ~1 px: narrow windows, and its placement along the dispersion is kept
SEARCH = int(os.environ.get("ALIGN_SEARCH", "30" if _POLY else "90")); SEARCH_Y = int(os.environ.get("ALIGN_SEARCH_Y", "20" if _POLY else "130"))
DY0 = os.environ.get("ALIGN_DY0", "1" if _POLY else "0") == "1"
NX = 4088; STARS = "align_stars.parquet" if _G.backend_name() == "v0.8" else "align_stars_poly.parquet"

_W = {}
def _init():
    if "be" in _W: return
    import jax; jax.config.update("jax_enable_x64", True)
    from rdt import geometry as G, flight
    from roman_disperser.pipeline import load_sensitivities
    from roman_disperser import paths
    from roman_disperser.elements import GRISM
    C = flight.catalog(["ra", "dec", "segment_flux", "fluxfrac_radius_50", "star"]); C["mag"] = 31.4 - 2.5 * np.log10(C.segment_flux.clip(1))
    _W.update(be=G.Backend(), G=G, flight=flight, cat=C[C.mag < MAG_HI + 2.5].reset_index(drop=True), wl=np.arange(0.95, 2.0, 0.0005),
              sens=lambda sca, wl: np.asarray(load_sensitivities(paths.sensitivity_dir(element=GRISM), sca, wl, ["1"])["1"], float))

def _peak(v, k):
    """sub-pixel position of the extremum at index k (parabola through 3 points)"""
    if k <= 0 or k >= len(v) - 1: return float(k)
    d = v[k-1] - 2 * v[k] + v[k+1]
    return float(k) if d == 0 else k + 0.5 * (v[k-1] - v[k+1]) / d

def _edges(ys, along, model):
    """(blue, red) offsets [px] of the data trace ends relative to the model's, from smoothed-gradient extrema"""
    from scipy.ndimage import median_filter, gaussian_filter1d
    a = np.asarray(along, float); bad = ~np.isfinite(a)
    if bad.mean() > 0.2: return np.nan, np.nan
    a[bad] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), a[~bad])
    g = np.gradient(gaussian_filter1d(median_filter(a, 9, mode="nearest"), 2.0)); gm = np.gradient(gaussian_filter1d(model, 2.0))
    kb, kr = int(np.argmax(gm)), int(np.argmin(gm)); noise = 1.4826 * np.median(np.abs(g - np.median(g)))
    def find(k, sign, centre, half):
        lo, hi = max(int(centre) - half, 2), min(int(centre) + half + 1, len(g) - 2)
        if hi - lo < 8: return np.nan
        seg = sign * g[lo:hi]; j = int(np.argmax(seg))
        if seg[j] < 8 * noise or j in (0, len(seg) - 1): return np.nan
        return _peak(sign * g, lo + j) - _peak(sign * gm, k)
    blue = find(kb, 1, kb, SEARCH_Y)                       # the blue cut-on is the sharp, high-S/N end: primary
    red = find(kr, -1, kr + blue, 12) if np.isfinite(blue) else np.nan   # the red cut-off only as a check, near where the blue end puts it
    return blue, red

def measure_unit(args):
    """star measurements of one unit with the header pointing: list of dicts"""
    E, sca = args; warnings.filterwarnings("ignore"); _init()
    import asdf
    G, flight, be, wl = _W["G"], _W["flight"], _W["be"], _W["wl"]; t0 = time.time()
    f = flight.l2_path(E, sca)
    if not os.path.exists(f): return []
    with asdf.open(f, lazy_load=True, memmap=True, ignore_missing_extensions=True) as af:
        r = af.tree["roman"]; data = np.asarray(r["data"], np.float64); dq = np.asarray(r["dq"])
    data = np.where(dq == 0, data, np.nan); data -= np.nanmedian(data[::7, ::7])
    pointing = flight.header_pointing(E); ch = G.Chain(be, sca, pointing, order="1"); sens = _W["sens"](sca, wl)
    C = _W["cat"]; xa, ya = ch.anchor(C.ra.values, C.dec.values); near = (np.abs(xa - 2044) < 2600) & (np.abs(ya - 2044) < 3400)
    C = C[near].assign(xa=xa[near], ya=ya[near]); S = C[C.star & (C.mag > MAG_LO) & (C.mag < MAG_HI) & (C.fluxfrac_radius_50 < 0.30)]
    off = np.arange(-SEARCH, SEARCH + 1); rows = []
    for _, q in S.iterrows():
        # isolation in the model frame: no comparably bright source whose trace overlaps within +-8 px across
        nb = C[(np.abs(C.xa - q.xa) < 8) & (np.abs(C.ya - q.ya) < 900) & (C.mag < q.mag + 2.5)]
        if len(nb) > 1: continue
        dx, dy = ch.shifts(float(q.xa), float(q.ya), wl); g = np.isfinite(dx) & np.isfinite(dy) & (sens > 0)
        if g.sum() < 500: continue
        px = q.xa + dx[g] - 1; py = q.ya + dy[g] - 1; MY = SEARCH_Y + 20
        if px.min() < SEARCH + 5 or px.max() > NX - SEARCH - 5 or py.min() < MY + 2 or py.max() > NX - MY - 2: continue
        ys = np.arange(int(py.min()) - MY, int(py.max()) + MY); o = np.argsort(py); xc = np.interp(ys, py[o], px[o])
        cut = np.array([np.interp(x0 + off, np.arange(NX), data[y]) for y, x0 in zip(ys, xc)])
        inner = (ys >= py.min() + 100) & (ys <= py.max() - 100)
        prof = np.nanmedian(cut[inner], axis=0)
        if not np.isfinite(prof).all(): continue
        prof = prof - np.median(prof); i = int(np.argmax(prof)); sn = prof[i] / (1.4826 * np.median(np.abs(prof - np.median(prof))) + 1e-9)
        if sn < 8 or i < 4 or i > 2 * SEARCH - 4: continue
        w = slice(i - 3, i + 4); ddx = float((off[w] * prof[w]).sum() / prof[w].sum()); blue = red = np.nan
        if q.mag < MAG_EDGE:
            along = np.nansum(cut[:, i-3:i+4], axis=1) - 0.5 * (np.nansum(cut[:, i-13:i-6], axis=1) + np.nansum(cut[:, i+7:i+14], axis=1))
            model = np.interp(ys, py[o], sens[g][o], left=0.0, right=0.0); blue, red = _edges(ys, along, model)
        rows.append(dict(exposure=E, sca=int(sca), ra=float(q.ra), dec=float(q.dec), mag=float(q.mag), xa=float(q.xa), ya=float(q.ya),
                         dx=ddx, dy_blue=blue, dy_red=red, sn=float(sn)))
    print(f"  {flight.unit_tag(E, sca)}: {len(rows)} star traces ({time.time() - t0:.0f}s)", flush=True)
    return rows

def measure(exps=None, nproc=6):
    from rdt import flight
    ex = flight.exposures(); units = [(E, sca) for E in (exps or sorted(ex)) for sca in range(1, 19)]; rows = []
    if nproc > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(nproc) as pool:
            for r in pool.imap_unordered(measure_unit, units): rows += r
    else:
        for u in units: rows += measure_unit(u)
    T = pd.DataFrame(rows)
    if os.path.exists(STARS) and exps:   # partial re-measurement: replace those exposures
        old = pd.read_parquet(STARS); T = pd.concat([old[~old.exposure.isin(exps)], T], ignore_index=True)
    T.to_parquet(STARS, index=False); print(f"wrote {STARS}: {len(T)} star measurements in {T.groupby(['exposure', 'sca']).ngroups} units")
    return T

def _consensus(S):
    """dy per star (both ends agreeing, else NaN) and an outlier flag against the unit's median offset"""
    S = S.copy(); both = np.isfinite(S.dy_blue) & np.isfinite(S.dy_red) & (np.abs(S.dy_blue - S.dy_red) < EDGE_TOL)
    S["dy"] = np.where(both, 0.5 * (S.dy_blue + S.dy_red), S.dy_blue); S["use"] = True   # blue end alone when the red end is not detected
    if DY0: S["dy"] = 0.0   # trust the model along the dispersion: correct the placement across it only
    for (E, sca), g in S.groupby(["exposure", "sca"]):
        mx = np.median(g.dx); bad = np.abs(g.dx - mx) > 6     # a wrong (neighbour's) trace is tens of px away
        if np.isfinite(g.dy).sum() >= 2: my = np.nanmedian(g.dy[~bad]) if (~bad & np.isfinite(g.dy)).any() else np.nan; bad |= np.isfinite(g.dy) & (np.abs(g.dy - my) > 6)
        S.loc[g.index, "use"] = ~bad.values
    return S

def _fit_pointing(be, G, sca, p0, g, free_pa=True, pa=None):
    """effective pointing for which anchor(star) = anchor_header(star) + (dx, dy)"""
    from scipy.optimize import least_squares
    ra, dec = g.ra.values, g.dec.values; tx = g.xa.values + g.dx.values; ty = g.ya.values + g.dy.values; hy = np.isfinite(ty)
    cd = np.cos(np.radians(p0[1]))
    def res(v):
        p = (p0[0] + v[0] / 3600 / cd, p0[1] + v[1] / 3600, (p0[2] + v[2]) if free_pa else pa)
        x, y = G.Chain(be, sca, p, order="1").anchor(ra, dec); return np.r_[(x - tx) / 0.3, (y[hy] - ty[hy]) / 1.0]
    f = least_squares(res, [0.0, 0.0, 0.0] if free_pa else [0.0, 0.0], x_scale=[1.0, 1.0, 0.01][:3 if free_pa else 2])
    v = f.x; p = (p0[0] + v[0] / 3600 / cd, p0[1] + v[1] / 3600, (p0[2] + v[2]) if free_pa else pa); r = res(v)
    return p, float(np.sqrt(np.mean((r[:len(ra)] * 0.3) ** 2))), (float(np.sqrt(np.mean(r[len(ra):] ** 2))) if hy.any() else np.nan)

def _to_frame(p, p0):
    """pointing offset in the frame that rotates with the PA: (along the PA direction, perpendicular) [arcsec], dPA [deg]"""
    de = (p[0] - p0[0]) * np.cos(np.radians(p0[1])) * 3600; dn = (p[1] - p0[1]) * 3600; a = np.radians(p0[2])
    return de * np.cos(a) - dn * np.sin(a), de * np.sin(a) + dn * np.cos(a), p[2] - p0[2]
def _from_frame(u, v, dpa, p0):
    a = np.radians(p0[2]); de = u * np.cos(a) + v * np.sin(a); dn = -u * np.sin(a) + v * np.cos(a)
    return (p0[0] + de / 3600 / np.cos(np.radians(p0[1])), p0[1] + dn / 3600, p0[2] + dpa)

def fit():
    import jax; jax.config.update("jax_enable_x64", True)
    from rdt import geometry as G, flight
    warnings.filterwarnings("ignore")
    S = _consensus(pd.read_parquet(STARS)); be = G.Backend(); ex = flight.exposures(); rows = {}
    for (E, sca), g in S[S.use].groupby(["exposure", "sca"]):      # full fits
        p0 = flight.header_pointing(E)
        if len(g) >= NMIN_FULL and np.isfinite(g.dy).sum() >= 2:
            p, rx, ry = _fit_pointing(be, G, sca, p0, g)
            for _ in range(2):   # reject stars the rigid solution cannot place (a neighbour's trace or edge): > 2.5 px across, > 4 px along
                x, y = G.Chain(be, sca, p, order="1").anchor(g.ra.values, g.dec.values); ex_ = np.abs(x - g.xa.values - g.dx.values); ey_ = np.abs(y - g.ya.values - g.dy.values)
                keep = (ex_ < 2.5) & ~(ey_ > 4.0)
                if keep.all() or keep.sum() < NMIN_FULL or np.isfinite(g.dy[keep]).sum() < 2: break
                g = g[keep]; p, rx, ry = _fit_pointing(be, G, sca, p0, g)
            rows[(E, sca)] = dict(ra=p[0], dec=p[1], pa=p[2], n_stars=len(g), n_edge=int(np.isfinite(g.dy).sum()), rms_x=rx, rms_y=ry, method="full")
    full = pd.DataFrame([dict(exposure=E, sca=sca, **dict(zip(("u", "v", "dpa"), _to_frame((r["ra"], r["dec"], r["pa"]), flight.header_pointing(E))))) for (E, sca), r in rows.items()])
    tmpl = full.groupby("sca")[["u", "v", "dpa"]].median() if len(full) else pd.DataFrame()
    for E in sorted(ex):
        p0 = flight.header_pointing(E)
        for sca in range(1, 19):
            if (E, sca) in rows: continue
            g = S[(S.exposure == E) & (S.sca == sca) & S.use]
            if sca not in tmpl.index:
                rows[(E, sca)] = dict(ra=p0[0], dec=p0[1], pa=p0[2], n_stars=len(g), n_edge=0, rms_x=np.nan, rms_y=np.nan, method="none"); continue
            t = tmpl.loc[sca]; pt = _from_frame(t.u, t.v, t.dpa, p0)
            if len(g) >= 1 and np.isfinite(g.dy).any():   # shift from the unit's own stars, PA offset from the SCA template
                p, rx, ry = _fit_pointing(be, G, sca, p0, g, free_pa=False, pa=pt[2]); rows[(E, sca)] = dict(ra=p[0], dec=p[1], pa=p[2], n_stars=len(g), n_edge=int(np.isfinite(g.dy).sum()), rms_x=rx, rms_y=ry, method="shift")
            else:
                rows[(E, sca)] = dict(ra=pt[0], dec=pt[1], pa=pt[2], n_stars=len(g), n_edge=0, rms_x=np.nan, rms_y=np.nan, method="template")
    A = pd.DataFrame([dict(exposure=E, sca=sca, **r) for (E, sca), r in sorted(rows.items())])
    hp = [flight.header_pointing(E) for E in A.exposure]; A["ra_hdr"] = [h[0] for h in hp]; A["dec_hdr"] = [h[1] for h in hp]; A["pa_hdr"] = [h[2] for h in hp]
    fr = [_to_frame((r.ra, r.dec, r.pa), h) for r, h in zip(A.itertuples(), hp)]; A["u"] = [f[0] for f in fr]; A["v"] = [f[1] for f in fr]; A["dpa"] = [f[2] for f in fr]
    A["ok"] = A.method != "none"; A.to_parquet(flight.ALIGN, index=False)
    print(A.groupby("method").size().to_string()); print(f"rms of the full fits: across {A.rms_x[A.method == 'full'].median():.2f} px, along {A.rms_y[A.method == 'full'].median():.2f} px (medians)")
    print("per-SCA offset from the header pointing [arcsec in the PA frame, deg], median and scatter over exposures:")
    print(A[A.method == "full"].groupby("sca")[["u", "v", "dpa"]].agg(["median", "std"]).round(3).to_string()); print("wrote", flight.ALIGN)
    return A

if __name__ == "__main__":
    a = [v for v in sys.argv[1:] if not v.startswith("--")]; mode = a[0] if a else "all"
    opt = {v.split("=")[0]: v.split("=")[1] for v in sys.argv[1:] if v.startswith("--") and "=" in v}
    exps = opt["--exposures"].split(",") if "--exposures" in opt else None
    if mode in ("measure", "all"): measure(exps, int(opt.get("--nproc", "6")))
    if mode in ("fit", "all"): fit()
