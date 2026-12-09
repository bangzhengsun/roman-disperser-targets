"""The new (SCA-local float32 trace + float64 positions) and legacy position chains agree to < 5e-3 px, and the
anchor equals the production driver's nominal source position.  Run: python -m pytest tests/ (needs ROMAN_DISPERSER_DATA)."""
import numpy as np
from rdt import geometry as G


def test_local_vs_legacy_chain():
    assert G.V08Backend.HAS_LOCAL, "roman_disperser too old: optical_model_jax.trace_sca missing"
    new, old = G.V08Backend(), G.V08Backend(mode="legacy")
    pt = (35.71, -4.76, 70.0); rng = np.random.default_rng(1)
    ra = pt[0] + rng.uniform(-0.35, 0.35, 600); dec = pt[1] + rng.uniform(-0.35, 0.35, 600)
    sca = G.which_sca(new, ra, dec, pt); wl = np.linspace(1.0, 1.93, 8); worst = 0.0
    for s in sorted(set(sca) - {0}):
        m = sca == s
        xa, ya = new.anchor(s, ra[m], dec[m], pt); xo, yo = old.anchor(s, ra[m], dec[m], pt)
        assert np.abs(xa - xo).max() < 1e-2 and np.abs(ya - yo).max() < 1e-2
        for k in range(0, int(m.sum()), 10):
            dx, dy = new.shifts(s, "1", xa[k], ya[k], wl); ex, ey = old.shifts(s, "1", xa[k], ya[k], wl)
            worst = max(worst, np.abs(dx - ex).max(), np.abs(dy - ey).max())
    assert worst < 5e-3, worst


def test_shifts_shape_and_direction():
    be = G.V08Backend(); dx, dy = be.shifts(5, "1", 2000.0, 2000.0, np.array([1.0, 1.5, 1.93]))
    assert dx.shape == (3,) and np.all(np.diff(dy) > 0)      # dispersion along +y
