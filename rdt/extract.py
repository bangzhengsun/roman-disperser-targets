"""Coordinates in, Roman WFI grism spectra out (flight data, ``SIM=flight``).

    python -m rdt.extract --ra 52.70000 --dec -52.60000 [--id NAME] --out DIR
    python -m rdt.extract targets.csv --out DIR [--nproc 4]          # columns: id, ra, dec [deg]

or from python:  ``from rdt.extract import extract; r = extract(52.70000, -52.60000)``

This is the fast direct extraction used for the A3128 field (every source with F158 < 24), not the joint forward-model
solve of ``rdt.targets_run``. Per target:

  1 locate     every (exposure, SCA) that holds the whole order-1 trace, 1.00-1.93 um (2026-12 flight optical model,
               effective pointing of each unit from ``rdt.align``)
  2 cut out    the frame resampled along the predicted trace: 846 wavelength pixels of 11 A x 31 pixels of 0.11" across;
               pixels with a data-quality flag are dropped
  3 clean      predicted light of all other catalogue sources in the same pixels (order 1 to F158 < 24.5, order 0 to < 22,
               order 2 to < 17.5; flat f_lambda at the F158 flux, Gaussian profile of the catalogue size), scaled to the
               data with one factor per cutout fitted > 3 px from the target's trace, and subtracted. Neighbours' emission
               lines are NOT modelled: compare the two PAs
  4 background per column, median of the pixels > 6 px from the trace that no source is predicted to touch
  5 stack      pixel-by-pixel median (>= 2 exposures), for all exposures and for each PA; errors from the scatter between
               exposures
  6 1D         sum over +-2 px, flux calibrated with the in-flight sensitivity and the aperture fraction A(r50)

Products in DIR:  <id>.fits  (SPEC1D table; SCI2D, ERR2D, NEXP, MODEL2D = contamination subtracted, SCI2D_PA1, SCI2D_PA2),
<id>.png, and summary.csv (one row per target, including the ones without coverage).

Needs RDT_DATA_ROOT (L2 files) and RDT_CATALOG (source catalogue, see ``rdt.flight``). ``r50`` for the aperture correction
comes from the catalogue source within MATCH arcsec of the position, or from an ``r50`` column [arcsec] of targets.csv.

Caveats: wavelengths are the model's, with a zero-point uncertainty of about +-0.004 in z at 1.6 um; the errors are
underestimated for continuum fits (neighbouring pixels are correlated, residual contamination is not included); lines are
assumed to have the spatial extent of the continuum; the flux scale uses one sensitivity curve for all SCAs, which differ
from it by -12 to +20 %. Keep tables below ~2000 targets per run (all cutouts, ~0.2 MB each, are held in memory).
"""
import os, json, argparse, warnings
import numpy as np, pandas as pd

HW = 15; AP = 2                                        # cutout half width and extraction half width [px]
OFF = np.arange(-HW, HW + 1); WL = np.arange(1.00, 1.93, 0.0011)
WLF = np.arange(0.93, 2.02, 0.004)                     # grid on which traces are evaluated
LIM = {"1": 24.5, "0": 22.0, "2": 17.5}                # faintest F158 magnitude predicted in each order
FLOOR = 0.004                                          # DN/s per pixel: predicted light that counts as contamination
DROP = 1000.0                                          # drop pixels where the contamination exceeds this x the target's expected peak
SELF = 0.35; MATCH = 0.5                               # arcsec: never subtract a source this close; catalogue match radius
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "flight")


# ---------------------------------------------------------------- calibration
class Calibration:
    """f_lambda [1e-17 erg/s/cm2/A] = rate [DN/s per 11 A pixel] * cal(r50).

    cal = 1 / (11 A * sens * A(r50)); sens = pre-flight curve of SCA 16 x mean flight correction. A(r50) is the fraction of
    the flux inside +-2 px, from the comparison of the spectra with F158 photometry (stars and galaxies, F158 < 22)."""
    REF_SCA = 16; R_DEFAULT = 0.34; R_RANGE = (0.136, 1.8)

    def __init__(self):
        from rdt import flight
        self.sens = preflight_sens(self.REF_SCA, "1", WL) * flight.sens_corr(0, WL)        # SCA 0: the mean correction
        corr = flight.sens_corr(0, WL); band = (WL > 1.38) & (WL < 1.77)
        self.m = json.load(open(os.path.join(DATA, "aperture_model.json"))); self.corr_f158 = float(corr[band].mean())

    def aperture_fraction(self, r50):
        r = float(r50) if np.isfinite(r50) and r50 > 0 else self.R_DEFAULT; r = np.clip(r, *self.R_RANGE)
        return self.m["c0"] / (1 + (r / self.m["r0_arcsec"]) ** self.m["p"]) / self.corr_f158

    def peak(self, mag):
        """expected DN/s in the central pixel of a compact source of this F158 magnitude (24 if unknown), flat f_lambda"""
        return self.sens * 11 * 3631e-23 * 10 ** (-0.4 * (mag if np.isfinite(mag) else 24.0)) * 2.998e18 / 15772.0 ** 2 * 0.235

    def cal(self, r50):
        return 1e17 / (11.0 * self.sens * self.aperture_fraction(r50))


def preflight_sens(sca, order, wl):
    from roman_disperser.pipeline import load_sensitivities
    from roman_disperser import paths
    from roman_disperser.elements import GRISM
    return np.asarray(load_sensitivities(paths.sensitivity_dir(element=GRISM), int(sca), wl, [order])[order], float)


# ---------------------------------------------------------------- 1. locate
def locate(targets):
    """Table of (id, ra, dec, exposure, sca, xa, ya) for every unit that holds a target's whole order-1 trace."""
    from rdt import geometry as G, flight
    be = G.Backend(); wl = np.arange(1.00, 1.931, 0.03); m = 8; rows = []       # m px on each side: aperture + some background
    ra, dec = targets.ra.values.astype(float), targets.dec.values.astype(float)
    for E in sorted(flight.exposures()):
        for sca in range(1, 19):
            ch = G.Chain(be, sca, flight.unit_pointing(E, sca), order="1"); xa, ya = ch.anchor(ra, dec)
            for n in np.flatnonzero((xa > 20) & (xa < 4140) & (ya > 500) & (ya < 4700)):
                dx, dy = ch.shifts(float(xa[n]), float(ya[n]), wl); x = xa[n] + dx; y = ya[n] + dy
                if np.nanmin(x) > m and np.nanmax(x) < 4088 - m and np.nanmin(y) > 4 and np.nanmax(y) < 4084:
                    rows.append(dict(id=targets.id.values[n], ra=ra[n], dec=dec[n], exposure=E, sca=sca, xa=float(xa[n]), ya=float(ya[n])))
    L = pd.DataFrame(rows, columns=["id", "ra", "dec", "exposure", "sca", "xa", "ya"])
    return L[[os.path.exists(flight.l2_path(E, s)) for E, s in zip(L.exposure, L.sca)]].reset_index(drop=True) if len(L) else L


# ---------------------------------------------------------------- 2-3. cutouts and predicted contamination
_W = {}
def _init():
    warnings.filterwarnings("ignore")
    if _W: return
    import jax; jax.config.update("jax_enable_x64", True)
    from rdt import geometry as G, flight
    C = flight.catalog(["ra", "dec", "segment_flux", "fluxfrac_radius_50"]); C["mag"] = 31.4 - 2.5 * np.log10(C.segment_flux.clip(1))
    _W.update(G=G, flight=flight, be=G.Backend(), cat=C[C.mag < max(LIM.values())].reset_index(drop=True))


def cut_unit(job):
    """cutouts of all targets in one (exposure, SCA): list of (id, exposure, sca, pa, data, predicted contamination)"""
    import asdf
    from scipy.ndimage import map_coordinates
    E, sca, rows = job; _init(); G, flight, be, C = _W["G"], _W["flight"], _W["be"], _W["cat"]
    pt = flight.unit_pointing(E, sca); ch = {o: G.Chain(be, sca, pt, order=o) for o in LIM}
    S = {o: preflight_sens(sca, o, WLF) * flight.sens_corr(sca, WLF) for o in LIM}
    tr = []                                                                     # 0-indexed trace of every target on the WL grid
    for r in rows:
        dx, dy = (np.asarray(v, float) for v in ch["1"].shifts(r["xa"], r["ya"], WLF))
        tr.append((dx, dy, np.interp(WL, WLF, r["xa"] + dx - 1), np.interp(WL, WLF, r["ya"] + dy - 1)))
    y0 = max(int(min(t[3].min() for t in tr)) - 2, 0); y1 = min(int(max(t[3].max() for t in tr)) + 4, 4088)    # only these rows are read
    with asdf.open(flight.l2_path(E, sca), lazy_load=True, memmap=True, ignore_missing_extensions=True) as af:
        R = af.tree["roman"]; d = np.asarray(R["data"][y0:y1], float); dq = np.asarray(R["dq"][y0:y1])
    good = (dq == 0) & np.isfinite(d); d = np.where(good, d, 0.0); good = good.astype(float)
    xa, ya = ch["1"].anchor(C.ra.values, C.dec.values); near = (np.abs(xa - 2044) < 2400) & (np.abs(ya - 2044) < 4400)
    N = C[near].assign(xa=xa[near], ya=ya[near]); cd = np.cos(np.deg2rad(N.dec.values)); lam = WLF * 1e4; out = []
    for r, (dx, dy, xg, yg) in zip(rows, tr):
        Y = np.repeat(yg[None, :] - y0, len(OFF), 0); X = xg[None, :] + OFF[:, None]
        c = map_coordinates(d, [Y, X], order=1, mode="constant", cval=0.0)
        c = np.where(map_coordinates(good, [Y, X], order=1, mode="constant", cval=0.0) > 0.99, c, np.nan)
        P = np.zeros_like(c); sep = np.hypot((N.ra.values - r["ra"]) * cd, N.dec.values - r["dec"]) * 3600
        for o in LIM:
            # sources that can put order o on this cutout: their trace is displaced like the target's own order-o shifts
            dxo, dyo = (dx, dy) if o == "1" else (np.asarray(v, float) for v in ch[o].shifts(r["xa"], r["ya"], WLF))
            g = np.isfinite(dxo) & np.isfinite(dyo) & (S[o] > 0.003 * S[o].max())
            if g.sum() < 5: continue
            sel = (N.mag.values < LIM[o]) & ((sep > SELF) if o == "1" else True) \
                & (N.xa.values + dxo[g].max() > xg.min() - HW - 45) & (N.xa.values + dxo[g].min() < xg.max() + HW + 45) \
                & (N.ya.values + dyo[g].max() > yg.min() - 25) & (N.ya.values + dyo[g].min() < yg.max() + 25)
            for q in N[sel].itertuples():
                ddx, ddy = (np.asarray(v, float) for v in ch[o].shifts(float(q.xa), float(q.ya), WLF)); k = np.isfinite(ddx) & np.isfinite(ddy) & (S[o] > 0)
                if k.sum() < 5: continue
                yq = q.ya - 1 + ddy[k]; xq = q.xa - 1 + ddx[k]; s = np.argsort(yq); flam = 3631e-23 * 10 ** (-0.4 * q.mag) * 2.998e18 / 15772.0 ** 2
                rate = (S[o][k] * flam * np.abs(np.gradient(lam[k]) / np.gradient(yq)))[s]; yq, xq = yq[s], xq[s]         # DN/s per detector row
                inr = (yg >= yq[0]) & (yg <= yq[-1])
                if not inr.any(): continue
                dist = np.interp(yg, yq, xq) - xg
                if np.min(np.abs(dist[inr])) > HW + 12: continue
                sg = np.hypot(1.7, q.fluxfrac_radius_50 / 0.11 / 1.177)
                P += np.where(inr, np.interp(yg, yq, rate), 0.0)[None, :] * np.exp(-0.5 * ((OFF[:, None] - dist[None, :]) / sg) ** 2) / (sg * 2.5066)
        out.append((r["id"], E, sca, float(pt[2]), c.astype("f4"), P.astype("f4")))
    return out


# ---------------------------------------------------------------- 3-5. clean and stack
def background(c, P, thr):
    """per-column background from rows > 6 px from the trace that no catalogue source is predicted to touch"""
    side = (np.abs(OFF) > 6)[:, None] & (P < thr) & np.isfinite(c); x = np.where(side, c, np.nan); b = np.nanmedian(x, axis=0)
    for j in np.flatnonzero(side.sum(0) < 6):           # too few clean pixels: borrow the +-25 neighbouring columns
        w = x[:, max(j - 25, 0):j + 26]; b[j] = np.nanmedian(w) if np.isfinite(w).sum() >= 12 else np.nan
    return b


def scale(c, P):
    """amplitude of the predicted contamination in this cutout, from the pixels > 3 px off the trace that it says are lit"""
    b = c - background(c, P, FLOOR)[None, :]; k = (np.abs(OFF) >= 4)[:, None] & (P > FLOOR) & np.isfinite(b)
    if k.sum() < 30: return 1.0
    x, y = P[k].astype(float), b[k]; a = np.sum(x * y) / np.sum(x * x)
    for _ in range(3):                                  # clip bad pixels and unmodelled light
        r = y - a * x; g = np.abs(r) < 4 * 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
        if g.sum() < 20: break
        a = np.sum(x[g] * y[g]) / np.sum(x[g] * x[g])
    return float(np.clip(a, 0.0, 3.0))


def clean(c, P, peak):
    """(neighbour- and background-subtracted cutout, scaled contamination, scale); peak = expected target peak per column"""
    c = c.astype(float); P = P.astype(float); f = scale(c, P); Q = f * P; a = c - Q; a = a - background(a, Q, 5 * FLOOR)[None, :]
    a[Q > np.maximum(DROP * peak, 5 * FLOOR)[None, :]] = np.nan                  # next to a very bright star: hopeless
    return a, Q, f


def stack(A):
    """median stack of cleaned cutouts: 2D median, 2D error, number of exposures, and the +-2 px sum with its error"""
    A = np.asarray(A, float); n = np.isfinite(A).sum(0); M = np.where(n >= 2, np.nanmedian(A, axis=0), np.nan); ap = np.abs(OFF) <= AP
    sig = 1.4826 * np.nanmedian(np.abs(A - M[None]), axis=0) * 1.2533 / np.sqrt(np.maximum(n, 1))
    ok = np.isfinite(M[ap]).all(0) & (sig[ap] > 0).all(0)
    s = np.where(ok, np.nansum(M[ap], axis=0), np.nan); e = np.where(ok, np.sqrt(np.nansum(sig[ap] ** 2, axis=0)), np.nan)
    return dict(sci=M, err=sig, n=n, s=s, e=e)


def pa_groups(pas, tol=2.0):
    """label 1, 2, ... of the dispersion direction of every exposure (roll angles within tol deg belong together)"""
    lab = np.zeros(len(pas), int); cen = []
    for i in np.argsort(pas):
        k = [j for j, c in enumerate(cen) if abs((pas[i] - c + 180) % 360 - 180) < tol]
        if not k: cen.append(pas[i]); k = [len(cen) - 1]
        lab[i] = k[0] + 1
    return lab, cen


# ---------------------------------------------------------------- driver
def match_catalogue(T):
    """add m158, r50 [arcsec] and sep [arcsec] of the nearest catalogue source within MATCH; an r50 column of T wins"""
    from astropy.coordinates import SkyCoord
    from rdt import flight
    C = flight.catalog(["ra", "dec", "segment_flux", "fluxfrac_radius_50"])
    i, s, _ = SkyCoord(T.ra.values, T.dec.values, unit="deg").match_to_catalog_sky(SkyCoord(C.ra.values, C.dec.values, unit="deg")); s = s.arcsec; hit = s < MATCH
    T = T.copy(); T["sep"] = s; T["m158"] = np.where(hit, 31.4 - 2.5 * np.log10(C.segment_flux.values[i].clip(1)), np.nan)
    r = np.where(hit, C.fluxfrac_radius_50.values[i], np.nan); T["r50"] = np.where(np.isfinite(T["r50"]), T["r50"], r) if "r50" in T else r
    return T


def extract_table(T, nproc=4, keep_cutouts=False):
    """Spectra of every target of T (columns id, ra, dec). Yields one dict per target, in order; ``n_exp`` = 0 if not covered."""
    from rdt import config
    if config.SIM != "flight": raise SystemExit("rdt.extract works on flight data: set SIM=flight")
    import jax; jax.config.update("jax_enable_x64", True)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    T = T.copy(); T["id"] = T["id"].astype(str)
    if T.id.duplicated().any(): raise ValueError("target ids are not unique: " + ", ".join(T.id[T.id.duplicated()].unique()[:5]))
    T = match_catalogue(T); L = locate(T); jobs = [(E, int(s), g.to_dict("records")) for (E, s), g in L.groupby(["exposure", "sca"])]; cuts = {}
    print(f"{len(T)} targets, {L.id.nunique()} covered; {len(L)} cutouts from {len(jobs)} detector frames", flush=True)
    def collect(res):
        for i, E, sca, pa, c, P in res: cuts.setdefault(i, []).append((E, sca, pa, c, P))
    if nproc > 1 and len(jobs) > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(min(nproc, len(jobs)), initializer=_init) as pool:
            for k, res in enumerate(pool.imap_unordered(cut_unit, jobs)):
                collect(res)
                if (k + 1) % 20 == 0: print(f"  {k + 1}/{len(jobs)} frames", flush=True)
    else:
        for j in jobs: collect(cut_unit(j))
    K = Calibration()
    for t in T.itertuples():
        r = dict(id=t.id, ra=float(t.ra), dec=float(t.dec), m158=float(t.m158), r50=float(t.r50), sep=float(t.sep), wl=WL, off=OFF, n_exp=0, pa=[], n_pa=[])
        items = sorted(cuts.pop(t.id, []), key=lambda v: v[:2])
        if len(items) >= 2:
            C = [clean(c, P, K.peak(t.m158)) for *_, c, P in items]; A = np.array([c[0] for c in C]); lab, cen = pa_groups([v[2] for v in items])
            cal = K.cal(t.r50); st = stack(A); r.update(st, n_exp=len(items), pa=cen, n_pa=[int((lab == k + 1).sum()) for k in range(len(cen))], exposures=[v[0] for v in items], scas=[v[1] for v in items],
                model=np.nanmedian([c[1] for c in C], axis=0), contam_scale=float(np.median([c[2] for c in C])), cal=cal, ap_frac=K.aperture_fraction(t.r50), flam=st["s"] * cal, flam_err=st["e"] * cal)
            for k in range(len(cen)):
                if (lab == k + 1).sum() >= 2: r[f"pa{k + 1}"] = stack(A[lab == k + 1])
            if keep_cutouts: r["cutouts"] = A.astype("f4")
        elif items: r["n_exp"] = 1                       # a single exposure cannot be median stacked
        yield r


def extract(ra, dec, id="target", **kw):
    """Spectrum at one position [deg]; see extract_table for the returned dict (wl [um], flam, flam_err [1e-17], sci, ...)."""
    return next(iter(extract_table(pd.DataFrame([dict(id=id, ra=ra, dec=dec)]), **kw)))


# ---------------------------------------------------------------- products
def write_fits(r, path):
    from astropy.io import fits
    h = fits.Header(); h["OBJECT"] = r["id"]; h["RA_TARG"] = (r["ra"], "[deg] extraction position"); h["DEC_TARG"] = (r["dec"], "[deg] extraction position")
    h["NEXP"] = (r["n_exp"], "exposures stacked"); h["APFRAC"] = (round(float(r["ap_frac"]), 4), "flux fraction in +-2 px, corrected in FLAM"); h["CONTSCL"] = (round(r["contam_scale"], 3), "median scale of the contamination model")
    for k, v, c in (("F158MAG", r["m158"], "[AB] catalogue match"), ("R50", r["r50"], "[arcsec] used for APFRAC"), ("CATSEP", r["sep"], "[arcsec] to the nearest catalogue source")):
        if np.isfinite(v): h[k] = (round(v, 4), c)
    for k, (pa, n) in enumerate(zip(r["pa"], r["n_pa"])): h[f"PA{k + 1}"] = (round(pa, 3), "[deg] pa_aperture"); h[f"NEXP{k + 1}"] = n
    for E, s in zip(r["exposures"], r["scas"]): h["HISTORY"] = f"{E} wfi{s:02d}"
    u = "10**(-17) erg s-1 cm-2 Angstrom-1"; col = [("WAVELENGTH", r["wl"] * 1e4, "Angstrom"), ("FLAM", r["flam"], u), ("FLAM_ERR", r["flam_err"], u), ("RATE", r["s"], "adu/s"), ("RATE_ERR", r["e"], "adu/s")]
    for k in range(len(r["pa"])):
        if f"pa{k + 1}" in r: col += [(f"FLAM_PA{k + 1}", r[f"pa{k + 1}"]["s"] * r["cal"], u), (f"FLAM_ERR_PA{k + 1}", r[f"pa{k + 1}"]["e"] * r["cal"], u)]
    H = [fits.PrimaryHDU(header=h), fits.BinTableHDU.from_columns([fits.Column(name=n, format="D", array=a, unit=x) for n, a, x in col], name="SPEC1D")]
    w = fits.Header(); w["CTYPE1"] = "WAVE"; w["CUNIT1"] = "um"; w["CRPIX1"] = 1.0; w["CRVAL1"] = WL[0]; w["CDELT1"] = 0.0011; w["CTYPE2"] = "OFFSET"; w["CUNIT2"] = "arcsec"; w["CRPIX2"] = HW + 1.0; w["CRVAL2"] = 0.0; w["CDELT2"] = 0.11; w["BUNIT"] = "adu/s"
    im = [("SCI2D", r["sci"]), ("ERR2D", r["err"]), ("NEXP", r["n"]), ("MODEL2D", r["model"])] + [(f"SCI2D_PA{k + 1}", r[f"pa{k + 1}"]["sci"]) for k in range(len(r["pa"])) if f"pa{k + 1}" in r]
    H += [fits.ImageHDU(a.astype("i2" if n == "NEXP" else "f4"), header=w, name=n) for n, a in im]
    fits.HDUList(H).writeto(path, overwrite=True)


def plot(r, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    P = [(f"all ({r['n_exp']})", r["sci"])] + [(f"PA {k + 1} ({n})", r[f"pa{k + 1}"]["sci"]) for k, n in enumerate(r["n_pa"]) if f"pa{k + 1}" in r] + [("contamination\n(subtracted)", r["model"])]
    fig, axs = plt.subplots(len(P) + 1, 1, figsize=(11, 1.15 * len(P) + 4), gridspec_kw=dict(height_ratios=[1] * len(P) + [3.2], hspace=0.06)); band = (WL > 1.02) & (WL < 1.90)
    v = max(np.nanpercentile(r["sci"][np.abs(OFF) <= 3], 99), 3 * np.nanmedian(r["err"]))
    for ax, (lab, m) in zip(axs, P):
        ax.imshow(m, origin="lower", aspect="auto", cmap="gray_r", vmin=-0.4 * v, vmax=v, extent=[WL[0], WL[-1], -(HW + .5) * 0.11, (HW + .5) * 0.11], interpolation="nearest"); ax.set_xticks([])
        ax.text(0.008, 0.9, lab, transform=ax.transAxes, va="top", fontsize=9, bbox=dict(fc="w", ec="k", lw=0.6, pad=2)); ax.set_ylabel("[arcsec]", fontsize=8)
    ax = axs[-1]; f, e = r["flam"], r["flam_err"]; ax.fill_between(WL, -e, e, step="mid", color="0.8", label=r"$\pm1\sigma$"); ax.step(WL, f, where="mid", color="k", lw=0.8, label="all exposures"); ax.axhline(0, color="0.5", lw=0.6)
    if np.isfinite(f[band]).any():
        lo, hi = np.nanpercentile(f[band], [0.5, 99.8]); s = 3 * np.nanmedian(e[band]); ax.set_ylim(min(lo, -s) - 0.05 * (hi - lo), max(hi, s) + 0.15 * (hi - lo))
    ax.set_xlim(WL[0], WL[-1]); ax.set_xlabel(r"observed wavelength [$\mu$m]"); ax.set_ylabel(r"$f_\lambda$ [$10^{-17}$ erg s$^{-1}$ cm$^{-2}$ $\mathrm{\AA}^{-1}$]"); ax.legend(loc="upper right", frameon=True, fancybox=False, edgecolor="k", fontsize=9)
    axs[0].set_title(f"{r['id']}   RA {r['ra']:.6f}  Dec {r['dec']:.6f}" + (f"   F158 = {r['m158']:.2f}" if np.isfinite(r["m158"]) else "   no catalogue match"), fontsize=11); fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m rdt.extract", description="Sky coordinates -> Roman grism spectra (flight data).")
    p.add_argument("targets", nargs="?", help="csv with columns id, ra, dec [deg]"); p.add_argument("--ra", type=float); p.add_argument("--dec", type=float); p.add_argument("--id", default=None)
    p.add_argument("--out", default="spectra"); p.add_argument("--nproc", type=int, default=4); p.add_argument("--no-plot", action="store_true"); a = p.parse_args(argv)
    if a.targets: T = pd.read_csv(a.targets, dtype={"id": str})
    elif a.ra is not None and a.dec is not None: T = pd.DataFrame([dict(id=a.id or f"J{a.ra:.5f}{a.dec:+.5f}", ra=a.ra, dec=a.dec)])
    else: p.error("give a targets csv, or --ra and --dec")
    if not {"id", "ra", "dec"} <= set(T.columns): p.error("the targets csv needs the columns id, ra, dec")
    os.makedirs(a.out, exist_ok=True); os.environ.setdefault("RDT_EXPCACHE", os.path.join(os.path.abspath(a.out), "flight_exposures.json")); rows = []; band = (WL > 1.02) & (WL < 1.90)
    for r in extract_table(T, nproc=a.nproc):
        ok = "flam" in r; note = [] if ok else [["no exposure holds the whole order-1 trace", "only one exposure: not stacked"][r["n_exp"]]]
        if not np.isfinite(r["m158"]): note.append("no catalogue source within %.1f arcsec: aperture correction for r50 = %s" % (MATCH, "%.2f" % r["r50"] if np.isfinite(r["r50"]) else "%.2f (default)" % Calibration.R_DEFAULT))
        elif r["sep"] > SELF: note.append("catalogue source %.2f arcsec away was treated as a neighbour and subtracted" % r["sep"])
        if ok:
            write_fits(r, os.path.join(a.out, r["id"] + ".fits"))
            if not a.no_plot: plot(r, os.path.join(a.out, r["id"] + ".png"))
        rows.append(dict(id=r["id"], ra=r["ra"], dec=r["dec"], m158=r["m158"], r50=r["r50"], cat_sep=r["sep"], n_exp=r["n_exp"], n_pa="+".join(map(str, r["n_pa"])), contam_scale=r.get("contam_scale", np.nan),
                         valid_frac=float(np.isfinite(r["flam"][band]).mean()) if ok else 0.0, flam_median=float(np.nanmedian(r["flam"][band])) if ok else np.nan, flam_err_median=float(np.nanmedian(r["flam_err"][band])) if ok else np.nan, note="; ".join(note)))
    S = pd.DataFrame(rows); S.to_csv(os.path.join(a.out, "summary.csv"), index=False); print(S.round(4).to_string(index=False)); print("wrote", a.out)


if __name__ == "__main__":
    main()
