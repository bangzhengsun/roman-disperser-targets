"""Flight model folding guard and the cutout arithmetic of rdt.extract.  Run: SIM=flight python -m pytest tests/test_extract.py"""
import numpy as np
from rdt import extract as X, geometry as G

PT = (52.67916679, -52.53055436, 104.858872)


def _grid(n=41, half=0.6):
    t = np.linspace(-half, half, n); a, b = np.meshgrid(t, t); return PT[0] + a.ravel() / np.cos(np.radians(PT[1])), PT[1] + b.ravel()


def test_distant_sources_are_not_folded_onto_the_detector():
    be = G.PolyBackend(); ra, dec = _grid()
    for sca in range(1, 19):
        xf, yf = be.co.calculate_fpa_pos(ra, dec, *PT); xu, yu = be.co.convert_fpa_to_sca(xf, yf, sca, distortion=False)
        x, y = be.anchor(sca, ra, dec, PT); on = (x > 0) & (x < 4089) & (y > 0) & (y < 4089)
        assert on.any() and np.hypot(x - xu, y - yu)[on].max() < 60


def test_anchor_matches_the_delivered_model_on_the_detector():
    be = G.PolyBackend(); x0 = np.array([100., 2044., 4000.]); y0 = np.array([4000., 2044., 100.])
    for sca in (1, 8, 16):
        xf, yf = be.co.convert_sca_to_fpa(x0, y0, sca); p = np.hypot(*be.co.convert_fpa_to_sca(xf, yf, sca) - np.array([x0, y0]))
        assert p.max() < 1.0                                     # forward and inverse distortion polynomials agree


def test_clean_recovers_source_and_contamination_scale():
    rng = np.random.default_rng(0); n = len(X.WL); prof = np.exp(-0.5 * (X.OFF / 1.3) ** 2)[:, None] * np.ones(n)
    P = 0.5 * np.exp(-0.5 * ((X.OFF - 7) / 1.7) ** 2)[:, None] * np.ones(n)
    A = []
    for _ in range(9):
        a, Q, f = X.clean(0.7 + 0.2 * prof + 0.6 * P + rng.normal(0, 0.02, P.shape), P, np.full(n, 0.2)); assert abs(f - 0.6) < 0.05; A.append(a)
    st = X.stack(A); want = 0.2 * prof[np.abs(X.OFF) <= X.AP, 0].sum()
    assert abs(np.nanmedian(st["s"]) / want - 1) < 0.03 and (st["n"] == 9).all()


def test_pa_groups():
    lab, cen = X.pa_groups([114.9, 104.8, 104.9, 114.8]); assert list(lab) == [2, 1, 1, 2] and len(cen) == 2
