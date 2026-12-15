"""Flight data layer (``SIM=flight``): Roman WFI grism L2 exposures as delivered by MAST.

Layout: ``RDT_DATA_ROOT`` holds the L2 files ``<E>_wfi<nn>_grism_cal.asdf`` (flat, or one directory per exposure).
An exposure id ``E`` is the 25-character ``r<program:5><plan:2><pass:3><segment:3><observation:3><visit:3>_<exposure:4>``.

Pointing. The v0.8 optical model takes (ra, dec, PA) of the WFI_CEN aperture. The L2 headers give
``meta.pointing.target_ra / target_dec`` (target_aperture WFI_CEN) and ``pa_aperture``; PA = pa_aperture + 60 (the same
convention as the XMM-LSS simulation's WFICENPA). ``wcsinfo.roll_ref`` is the local V3 PA at each SCA's reference
pixel and must NOT be used. With the header pointing the model misses the flight traces by tens of pixels, differently
on each SCA (A3128, 2026-12: -16..-52 px across the dispersion, +60 px along it), so every unit (exposure, SCA) gets
its own *effective pointing* from ``rdt.align`` (table ``align.parquet`` in the work directory). ``unit_pointing``
returns it and falls back to the header pointing (with a warning) when the unit has not been aligned.

Catalogue and imaging. Instead of per-skycell L4 catalogues and L3 coadds, flight mode uses ONE source catalogue
(``RDT_CATALOG``, parquet; columns ra, dec, segment_flux [nJy, mag = 31.4 - 2.5 log10], fluxfrac_radius_50 [arcsec],
segment_area, semimajor, star [bool]) and ONE direct-image mosaic with a FITS WCS (``RDT_IMAGE``, optional
``RDT_IMAGE_WHT`` / ``RDT_IMAGE_ERR``) from which the morphology stamps are cut.
"""
import os, glob, json, warnings
import numpy as np, pandas as pd

ROOT = os.environ.get("RDT_DATA_ROOT", "")
CATALOG = os.environ.get("RDT_CATALOG", "")
IMAGE = os.environ.get("RDT_IMAGE", "")
IMAGE_WHT = os.environ.get("RDT_IMAGE_WHT", "")
IMAGE_ERR = os.environ.get("RDT_IMAGE_ERR", "")
from rdt import geometry as _G
BACKEND = _G.backend_name()
# v0.8 takes PA = pa_aperture + 60; the 2026-12 flight model ("poly") takes pa_aperture itself. Effective pointings and
# the header cache are model-specific, so each backend has its own files.
PA_OFFSET = 60.0 if BACKEND == "v0.8" else 0.0
_SFX = "" if BACKEND == "v0.8" else "_poly"
ALIGN = os.environ.get("RDT_ALIGN", f"align{_SFX}.parquet")
#: tables shipped with the package, used when the work directory (or RDT_ALIGN / RDT_SENS_CORR) has none: effective
#: pointings of programme 1061 (A3128, 18 exposures x 18 SCAs) and the flight / pre-flight sensitivity ratio.
SHIPPED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "flight")
EXPCACHE = os.environ.get("RDT_EXPCACHE", f"flight_exposures{_SFX}.json")


def l2_path(E, sca, root=None):
    root = root or ROOT
    for f in (f"{root}/{E}_wfi{int(sca):02d}_grism_cal.asdf", f"{root}/{E}/{E}_wfi{int(sca):02d}_grism_cal.asdf"):
        if os.path.exists(f): return f
    return f"{root}/{E}_wfi{int(sca):02d}_grism_cal.asdf"


def unit_tag(E, sca):
    """<pass><observation><exposure:02d>_wfi<nn>, e.g. r0106101001001002001_0003 / SCA 5 -> 1203_wfi05 (unique while the
    pass and observation numbers stay below 10; longer programmes get the full numbers)."""
    p, o, x = int(E[8:11]), int(E[14:17]), int(E[21:25])
    head = f"{p}{o}{x:02d}" if (p < 10 and o < 10 and x < 100) else f"{p:03d}{o:03d}{x:04d}"
    return f"{head}_wfi{int(sca):02d}"


def exposures(root=None, refresh=False):
    """exposure id -> (PA, ra, dec) of the header pointing (cached in the work directory)."""
    root = root or ROOT
    if os.path.exists(EXPCACHE) and not refresh:
        C = json.load(open(EXPCACHE))
        if C.get("root") == root: return {k: tuple(v) for k, v in C["exposures"].items()}
    import asdf
    files = sorted(glob.glob(f"{root}/r*_grism_cal.asdf") + glob.glob(f"{root}/r*/r*_grism_cal.asdf")); out = {}
    for f in files:
        E = os.path.basename(f)[:25]
        if E in out: continue
        with asdf.open(f, lazy_load=True, memmap=True, ignore_missing_extensions=True) as af:
            p = af.tree["roman"]["meta"]["pointing"]
            if str(p.get("target_aperture", "WFI_CEN")) != "WFI_CEN": warnings.warn(f"{E}: target_aperture is {p.get('target_aperture')}, not WFI_CEN")
            out[E] = ((float(p["pa_aperture"]) + PA_OFFSET) % 360.0, float(p["target_ra"]), float(p["target_dec"]))
    try: json.dump(dict(root=root, exposures=out), open(EXPCACHE, "w"))
    except Exception: pass
    return out


def header_pointing(E):
    pa, ra, dec = exposures()[E]; return (ra, dec, pa)


_ALIGN = {}
def align_table():
    if "t" not in _ALIGN:
        f = ALIGN if os.path.exists(ALIGN) else os.path.join(SHIPPED, "align_poly_01061.parquet")
        if f != ALIGN and ("RDT_ALIGN" in os.environ or BACKEND != "poly"): f = None   # an explicit table must exist; the shipped one is for the poly model
        _ALIGN["t"] = pd.read_parquet(f).set_index(["exposure", "sca"]) if f else None
    return _ALIGN["t"]


def unit_pointing(E, sca, aligned=True):
    """Effective (ra, dec, PA) of one unit for the v0.8 model: aligned if rdt.align has run, else the header pointing."""
    T = align_table() if aligned else None
    if T is not None and (E, int(sca)) in T.index:
        r = T.loc[(E, int(sca))]
        if bool(r.get("ok", True)): return (float(r.ra), float(r.dec), float(r.pa))
    if aligned and os.environ.get("RDT_ALIGN_QUIET", "0") != "1":
        warnings.warn(f"unit {unit_tag(E, sca)} is not aligned: using the header pointing (traces off by " + ("tens of px)" if BACKEND == "v0.8" else "up to ~4 px across the dispersion)"))
    return header_pointing(E)


def catalog(columns=None):
    """The flight source catalogue in the pipeline's columns."""
    if not CATALOG: raise SystemExit("SIM=flight needs RDT_CATALOG (parquet: ra, dec, segment_flux, fluxfrac_radius_50, segment_area, semimajor, star)")
    return pd.read_parquet(CATALOG, columns=columns)


class Mosaic:
    """Direct-image mosaic with a FITS WCS; ``xy`` has the interface of forward_star.CatAffine (0-indexed pixels)."""
    def __init__(self, sci=None, wht=None, err=None):
        from astropy.io import fits
        from astropy.wcs import WCS
        sci = sci or IMAGE; wht = wht or IMAGE_WHT; err = err or IMAGE_ERR
        if not sci: raise SystemExit("SIM=flight needs RDT_IMAGE (direct-image mosaic, FITS with a WCS)")
        self._h = [fits.open(sci, memmap=True)]; self.data = self._h[0][0].data; self.wcs = WCS(self._h[0][0].header)
        self.weight = self.err = None
        if wht: self._h.append(fits.open(wht, memmap=True)); self.weight = self._h[-1][0].data
        if err: self._h.append(fits.open(err, memmap=True)); self.err = self._h[-1][0].data
        sc = self.wcs.proj_plane_pixel_scales(); self.scale = float(np.mean([s.to_value("arcsec") for s in sc]))
    def xy(self, ra, dec):
        x, y = self.wcs.all_world2pix(np.asarray(ra, float), np.asarray(dec, float), 0); return x, y
    def close(self):
        for h in self._h: h.close()


def detector_axes(ch, ra, dec, step=1.0 / 3600):
    """Sky displacement (d ra cos dec, d dec) [deg] per +1 px along detector x and y at each source, from the chain's own
    sky -> anchor map (finite differences), i.e. including the unit's effective pointing and the local distortion.
    Returns ux, uy with shape (n, 2)."""
    ra = np.atleast_1d(np.asarray(ra, float)); dec = np.atleast_1d(np.asarray(dec, float)); n = ra.size; cd = np.cos(np.radians(dec))
    R = np.concatenate([ra, ra + step / cd, ra]); D = np.concatenate([dec, dec, dec + step])
    x, y = ch.anchor(R, D); x = np.asarray(x); y = np.asarray(y)
    # A = d(pix)/d(sky): columns = east, north
    a11 = (x[n:2*n] - x[:n]) / step; a21 = (y[n:2*n] - y[:n]) / step; a12 = (x[2*n:] - x[:n]) / step; a22 = (y[2*n:] - y[:n]) / step
    det = a11 * a22 - a12 * a21
    ux = np.stack([a22 / det, -a21 / det], 1); uy = np.stack([-a12 / det, a11 / det], 1)   # inverse: sky per pixel
    return ux, uy


def sens_corr(sca, wl_um):
    """Empirical flight / v0.8-model order-1 sensitivity ratio of one SCA on a wavelength grid [um] (1 if no file).
    Measured from field stars (grism/rdt_run/sens/measure_sens.py): observed DN/s over the rate predicted from the
    stars' photometry, so it carries the gain, the throughput error and the (skipped) flat's mean. File: RDT_SENS_CORR
    (default flight_sens_corr.npz in the work directory, else the table shipped with the package) with ``wl`` and ``sca<nn>`` arrays."""
    f = os.environ.get("RDT_SENS_CORR", "flight_sens_corr.npz")
    if not os.path.exists(f) and "RDT_SENS_CORR" not in os.environ: f = os.path.join(SHIPPED, "sens_corr.npz")
    if not os.path.exists(f): return np.ones(len(np.atleast_1d(wl_um)))
    z = np.load(f); k = f"sca{int(sca):02d}"; c = z[k] if k in z.files else z["all"]
    return np.interp(np.atleast_1d(wl_um), z["wl"], c)
