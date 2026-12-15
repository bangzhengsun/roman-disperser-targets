"""Roman WFI grism geometry: the instrument layer the ported Euclid forward model talks to.

Replaces the Euclid `optics/` + `chain.py` geometry half. `Chain` needs exactly two things from an
instrument, and everything else in the pipeline is written against `Chain`:

    anchor(ra, dec)      -> reference SCA position of a source
    shifts(xa, ya, wl)   -> (dx, dy) of each wavelength relative to that reference

Those two come from a **backend**, because the trace solution is not one fixed thing:

* `V08Backend`   -- the roman_disperser v0.8 optical-model delivery (golden frames, GRS PIT, XMM-LSS sims),
  evaluated with roman_disperser's SCA-local float32 trace + float64 source positions (2026-11 chain).
* `AxeConfBackend` -- an aXe `.conf` trace + dispersion solution (the IRSA Wang+2022 HLSS
  simulation uses `Roman.det1.07242020.conf`, which differs from v0.8 by +2..+75 px in x and
  +8..+24 px in y -- measured, see FINDINGS_R0_v20261016.md, so the two are NOT interchangeable).

Conventions, fixed here once and never re-derived downstream:

* **SCA pixel coordinates are roman_disperser's**: 1-indexed FITS, 1..4088, x = axis 1, y = axis 2.
  Anything that indexes a numpy array subtracts `PIX_ORIGIN`.
* **The anchor is a bookkeeping origin, not where any order's light lands.** For v0.8 it is the
  wavelength-independent `fpa_to_mpa` reference: a source whose anchor is y = 2044 on SCA 5 has its
  order-0 image at y ~ 521, its order-1 trace over y 1419-2298 and order 2 over y 2326-4032.
  `shifts()` returns each order's displacement *from the anchor*, so anchor + shift is the true
  position (verified to < 0.1 px against star_disperser in test_geometry.py). For a WCS-anchored
  backend the anchor is simply the direct image's pixel position of the source.
* **Dispersion runs along +y** (measured: +90.1 to +92.0 deg from +x). The ported v7 model hard-codes
  dispersion along x, so `to_model_frame()` does the transpose in ONE place. Nothing downstream
  should re-transpose.
"""
from rdt import config
import numpy as np
import jax.numpy as jnp

from roman_disperser.optical_model import RomanOpticalModel
from roman_disperser.elements import GRISM
from roman_disperser import optical_model_jax as omj, paths

PIX_ORIGIN = 1.0            # roman_disperser SCA coords are 1-indexed FITS
NX = 4088                   # science pixels per side
NSCA = 18
PIX_SCALE = 0.11            # arcsec/px (nominal; STPSF uses 0.1078577)
DISPERSION_AXIS = "y"       # measured, see FINDINGS_R0_v20261016.md
ANCHOR_ORDER = "0"          # which payload supplies the reference mapping (it is order-independent)

# aXe disperses along its own x axis; Roman along detector y. aXe configurations for Roman are
# therefore written in a frame rotated by +90 deg about the detector centre.
AXE_ROT_CENTER = 2044.0


# ===========================================================================
# Backends
# ===========================================================================

class V08Backend:
    """roman_disperser optical-model delivery (v0.8), evaluated with roman_disperser's current position chain.

    * anchor: ``optical_model_jax.get_sca_pos_f64`` -- the undispersed SCA position from float64 tangent-plane
      offsets, PA rotation and FPA->SCA map (the production driver's source position).
    * shifts: ``optical_model_jax.trace_sca`` -- the SCA-local re-expansion of the trace polynomials (float32
      intermediates kept small; p99 position error ~2.5e-4 px instead of ~2e-3 px for the legacy
      ``sca_to_fpa -> trace_beam -> mpa_to_sca`` chain). ``mode="legacy"`` (or env ``ROMAN_DISPERSER_POSITIONS``)
      selects the old chain; both agree to < 4e-3 px everywhere (tests/test_geometry_chain.py).
    Needs roman_disperser main >= 2026-11-07 (commit d283a67, ``trace_sca``); older installs fall back to the legacy
    chain with a warning.
    """

    name = "v0.8"
    HAS_LOCAL = hasattr(omj, "trace_sca") and hasattr(omj, "get_sca_pos_f64")

    def __init__(self, element=GRISM, model_path=None, mode=None):
        self.element = element
        self.model = RomanOpticalModel(str(model_path or paths.optical_model_path(element=element)))
        self._payloads = {}
        self.mode = mode
        if not self.HAS_LOCAL:
            import warnings
            warnings.warn("roman_disperser without optical_model_jax.trace_sca: using the legacy float32 position chain")

    def payload(self, sca, order="1"):
        key = (int(sca), str(order))
        if key not in self._payloads:
            self._payloads[key] = omj.make_sca_payload(self.model, sca=int(sca), order=str(order))
        return self._payloads[key]

    # -- interface -------------------------------------------------------
    def anchor(self, sca, ra, dec, pointing):
        """Undispersed (nominal) SCA position, 1-indexed, float64."""
        ra = np.asarray(ra, np.float64).ravel(); dec = np.asarray(dec, np.float64).ravel()
        p = self.payload(sca, ANCHOR_ORDER)
        if self.HAS_LOCAL and self.mode != "legacy":
            xs, ys = omj.get_sca_pos_f64(ra, dec, float(pointing[0]), float(pointing[1]), float(pointing[2]), p)
            return np.asarray(xs, float).ravel(), np.asarray(ys, float).ravel()
        xf, yf = sky_to_fpa(ra, dec, pointing)
        xm, ym = omj.fpa_to_mpa(p, jnp.asarray(xf), jnp.asarray(yf))
        return tuple(np.asarray(v, float).ravel() for v in omj.mpa_to_sca(p, xm, ym))

    def shifts(self, sca, order, xa, ya, wl):
        wl = np.asarray(wl, float).ravel(); n = wl.size
        p = self.payload(sca, order)
        if self.HAS_LOCAL:
            # float32 inputs: the exact arithmetic of the production renderer (trace_sca is float32 by design)
            xs, ys = omj.trace_sca(p, jnp.float32(xa), jnp.float32(ya), jnp.asarray(wl, jnp.float32), mode=self.mode)
            xs = np.asarray(xs, float).ravel(); ys = np.asarray(ys, float).ravel()
        else:
            p0 = self.payload(sca, ANCHOR_ORDER)
            xf, yf = omj.sca_to_fpa(p0, jnp.atleast_1d(float(xa)), jnp.atleast_1d(float(ya)))
            xm, ym = omj.trace_beam(p, jnp.broadcast_to(xf, (n,)), jnp.broadcast_to(yf, (n,)), jnp.asarray(wl))
            xs, ys = (np.asarray(v, float).ravel() for v in omj.mpa_to_sca(p, xm, ym))
        return xs - xa, ys - ya


class AxeConfBackend:
    """An aXe `.conf` trace + dispersion solution, as used by aXeSIM-made simulations.

    aXe parametrises the trace by *pixel offset along its own dispersion axis* (`dx`) and gives
    `(dy(dx), lambda(dx))`. We need the inverse, `(dx, dy)(lambda)`, obtained by inverting the
    monotonic `lambda(dx)` numerically on a dense grid.

    `rotate` says whether the beam's *offsets* are in a frame rotated 90 deg from the image.
    `rotate_field` says whether the conf's *field-dependent coefficients* are evaluated at the
    rotated position too. **Measured for the IRSA Wang+2022 products: rotate=True,
    rotate_field=False** -- the trace shape then matches to 0.3-2 px rms per source over its full
    ~850 rows, and the implied field dependence of DYDX_A_0, (-0.0064, -0.0121) px/px, matches the
    conf's own (-0.0058, -0.0124) evaluated at the un-rotated position. Evaluating the field terms
    at the rotated position instead leaves a +-25 px, y-dependent cross-dispersion error.
    **Measured for the IRSA Wang+2022 products: no.** Their slitless frames disperse along image x
    (mean bright-run length 3.0 px along x, 0 along y), i.e. they live in the aXe-native frame, which
    is rotated 90 deg from the real Roman detector orientation (v0.8: dispersion along +y). So those
    frames need `rotate=False` and, conveniently, are already in the dispersion-along-x frame the
    ported v7 model wants -- no `to_model_frame` transpose. The repo's own `TestBuild_rot_det1.conf`
    (note "rot") is the opposite case and needs `rotate=True`.

    `anchor` comes from the image WCS (the direct and slitless frames of such a simulation share
    one WCS), not from a focal-plane model -- which is also how flight data will work.
    """

    name = "aXe conf"
    BEAM = {"1": "A", "0": "B", "2": "C"}     # aXe convention: A = 1st order, B = 0th

    def __init__(self, conf_path, wcs=None, rotate=False, rotate_field=False,
                 dx_range=(-900, 900), ndx=4001):
        import sys
        from pathlib import Path
        wb = Path(config.AXE_WORKBENCH or (Path(paths.__file__).parents[2] / "workbench" / "20260220-grizli-comparison"))
        if str(wb) not in sys.path:
            sys.path.insert(0, str(wb))
        import grism_dispersion
        self.conf = grism_dispersion.aXeConf(conf_file=str(conf_path))
        self.wcs = wcs; self.rotate = bool(rotate); self.rotate_field = bool(rotate_field)
        self._dx = np.linspace(dx_range[0], dx_range[1], ndx)

    def _to_axe(self, x, y):
        """Image (x, y) -> where the conf's FIELD-DEPENDENT coefficients are evaluated."""
        if not (self.rotate and self.rotate_field):
            return x, y
        c = AXE_ROT_CENTER
        return c - (y - c), c + (x - c)          # rotation by +90 deg

    def _from_axe_offsets(self, ddx, ddy):
        """Conf-frame (along-dispersion, cross-dispersion) offsets -> image (dx, dy)."""
        return (ddx, ddy) if not self.rotate else (ddy, -ddx)

    def anchor(self, sca, ra, dec, pointing):
        if self.wcs is None:
            raise RuntimeError("AxeConfBackend needs a WCS to anchor; pass wcs=")
        x, y = self.wcs.all_world2pix(np.atleast_1d(ra), np.atleast_1d(dec), 0)
        return np.asarray(x, float) + PIX_ORIGIN, np.asarray(y, float) + PIX_ORIGIN

    def shifts(self, sca, order, xa, ya, wl):
        wl = np.asarray(wl, float).ravel()
        xr, yr = self._to_axe(float(xa), float(ya))
        ddy, lam = self.conf.get_beam_trace(x=xr, y=yr, dx=self._dx, beam=self.BEAM[str(order)])
        lam_um = np.asarray(lam, float) / 1e4
        o = np.argsort(lam_um)                                   # make lambda(dx) monotonic
        ddx_of_wl = np.interp(wl, lam_um[o], self._dx[o], left=np.nan, right=np.nan)
        ddy_of_wl = np.interp(wl, lam_um[o], np.asarray(ddy, float)[o], left=np.nan, right=np.nan)
        return self._from_axe_offsets(ddx_of_wl, ddy_of_wl)

    def wavelength_range(self, xa, ya, order="1"):
        xr, yr = self._to_axe(float(xa), float(ya))
        _, lam = self.conf.get_beam_trace(x=xr, y=yr, dx=self._dx, beam=self.BEAM[str(order)])
        lam = np.asarray(lam, float) / 1e4
        return float(lam.min()), float(lam.max())


class PolyBackend:
    """The 2026-12 flight optical model (``rdt/optmodel``: numpy, float64; IPAC/SSC delivery with a per-SCA chip
    distortion polynomial), selected with ``RDT_OPTMODEL=poly`` (or a path to another YAML of the same format).

    * anchor: the source's reference SCA position in *flight* pixels, ``convert_fpa_to_sca(..., distortion=True)`` of
      the tangent-plane position. The pointing is (ra, dec, PA) of WFI_CEN with **PA = pa_aperture** (focal_pa = 0),
      NOT pa_aperture + 60 as for v0.8 (``flight.PA_OFFSET`` follows the backend).
    * shifts: anchor -> FPA (distortion removed) -> order map + curvature/dispersion polynomials in MPA mm -> SCA pixels
      with the distortion applied, minus the anchor. Same call signature as V08Backend (scalar xa, ya; wl array).
    With the header pointing alone this places the A3128 order-1 traces to a few px (per-SCA offsets -3.7..+2.0 px
    across, < 1.5 px along; 0.5 px scatter within a unit), against tens of px for v0.8.
    """

    name = "poly"
    #: the chip-distortion polynomials are only used within this many px of the detector. They stay below 70 px there, but
    #: grow to 1e4 px further out and fold sources ~8000+ px away back onto the chip (SCA 1, 8, 9, 10). Farther sources
    #: keep their undistorted position, which is off the chip, so every "is it on the detector" cut rejects them.
    FOLD_MARGIN = 2500.0

    def __init__(self, model_path=None):
        import os, warnings
        from rdt.optmodel.optical_model import RomanOpticalModel as _ROM
        import rdt.optmodel as _pkg
        env = os.environ.get("RDT_OPTMODEL", "poly")
        path = model_path or (env if os.path.exists(env) else os.path.join(os.path.dirname(_pkg.__file__), "roman_wfi_grism_optmodel_poly_new3.yaml"))
        self.model = _ROM(str(path)); self.co = self.model.coords; self.path = str(path)
        self._tw = float(self.model.wl_reference)

    def anchor(self, sca, ra, dec, pointing):
        ra = np.asarray(ra, np.float64).ravel(); dec = np.asarray(dec, np.float64).ravel()
        xf, yf = self.co.calculate_fpa_pos(ra, dec, float(pointing[0]), float(pointing[1]), float(pointing[2]))
        xs, ys = (np.asarray(v, float).ravel() for v in self.co.convert_fpa_to_sca(xf, yf, int(sca), distortion=False))
        near = (np.abs(xs - 2044) < 2044 + self.FOLD_MARGIN) & (np.abs(ys - 2044) < 2044 + self.FOLD_MARGIN)
        if near.any(): xs[near], ys[near] = self.co.apply_chip_distortion(xs[near], ys[near], int(sca))
        return xs, ys

    def shifts(self, sca, order, xa, ya, wl):
        wl = np.asarray(wl, float).ravel(); sca = int(sca); order = str(order); M = self.model
        xf, yf = self.co.convert_sca_to_fpa(np.atleast_1d(float(xa)), np.atleast_1d(float(ya)), sca)
        xm, ym = M.get_map_coords(xf, yf, order=order); crv, ids = M.get_trace_coeffs(xf, yf, order=order)
        delx, dely = M._eval_beam_coeff(crv, ids, wl=wl)
        xs, ys = self.co.convert_mpa_to_sca(xm[0] + delx[:, 0], ym[0] + dely[:, 0], sca, distortion=True)
        return np.asarray(xs, float) - float(xa), np.asarray(ys, float) - float(ya)


def backend_name():
    """'poly' (new flight model) or 'v0.8'. Default: poly for SIM=flight, v0.8 otherwise; override with RDT_OPTMODEL
    (= v0.8 | poly | path to a YAML in the poly format)."""
    import os
    v = os.environ.get("RDT_OPTMODEL", "")
    if v in ("v0.8", "v08"): return "v0.8"
    if v: return "poly"
    return "poly" if config.SIM == "flight" else "v0.8"


def Backend(**kw):
    """The optical-model backend the pipeline runs with (see backend_name)."""
    return PolyBackend(**kw) if backend_name() == "poly" else V08Backend(**kw)


# Back-compat alias: the name used before backends existed.
RomanOptics = V08Backend


# ===========================================================================
# Sky and Chain
# ===========================================================================

def sky_to_fpa(ra, dec, pointing):
    """(ra, dec) [deg] -> FPA (xfpa, yfpa) [deg]. pointing = (ra, dec, pa). v0.8 only."""
    ra = np.asarray(ra, dtype=np.float64).ravel()
    dec = np.asarray(dec, dtype=np.float64).ravel()
    xf, yf = omj.get_fpa_pos(ra, dec, float(pointing[0]), float(pointing[1]), float(pointing[2]))
    return np.asarray(xf, float), np.asarray(yf, float)


class Chain:
    """Geometry of one (pointing, SCA) — the duck type the ported forward model consumes.

    Backend-agnostic: `backend` supplies `anchor` and `shifts`; everything else here is convention.
    """

    def __init__(self, backend, sca, pointing=None, order="1"):
        self.backend, self.sca, self.pointing, self.order = backend, int(sca), pointing, str(order)

    def anchor(self, ra, dec):
        """Reference SCA position (1-indexed) of sources at (ra, dec) — the origin `shifts` is
        measured from, not where any order's light lands. See the module docstring."""
        return self.backend.anchor(self.sca, ra, dec, self.pointing)

    def shifts(self, xa, ya, wl):
        """Trace shift (dx, dy) of each wavelength `wl` [micron] for a source anchored at (xa, ya),
        in the same frame `anchor` returns, so the dispersed position is (xa + dx, ya + dy)."""
        return self.backend.shifts(self.sca, self.order, xa, ya, wl)

    def trace(self, ra, dec, wl):
        """Absolute dispersed SCA positions of one source."""
        xa, ya = self.anchor(ra, dec)
        dx, dy = self.shifts(xa[0], ya[0], wl)
        return xa[0] + dx, ya[0] + dy

    def trace_at(self, xa, ya, wl):
        """Absolute dispersed positions for a source already given in SCA pixels."""
        dx, dy = self.shifts(xa, ya, wl)
        return xa + dx, ya + dy

    # ---- frame convention ------------------------------------------------
    @staticmethod
    def to_model_frame(a):
        """Detector array -> the ported model's frame (dispersion along x). The ONE place this happens."""
        return np.ascontiguousarray(np.swapaxes(np.asarray(a), -2, -1))

    @staticmethod
    def from_model_frame(a):
        return np.ascontiguousarray(np.swapaxes(np.asarray(a), -2, -1))


def which_sca(backend, ra, dec, pointing, margin=0.0, order=ANCHOR_ORDER):
    """SCA number each source falls on (0 = none), from the backend's anchor (undispersed) position. v0.8 backend only."""
    ra = np.atleast_1d(np.asarray(ra, float)); dec = np.atleast_1d(np.asarray(dec, float))
    out = np.zeros(ra.size, int)
    for sca in range(1, NSCA + 1):
        xs, ys = backend.anchor(sca, ra, dec, pointing)
        on = (xs > PIX_ORIGIN - margin) & (xs < NX + margin) & (ys > PIX_ORIGIN - margin) & (ys < NX + margin)
        out[on & (out == 0)] = sca
    return out
