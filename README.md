# roman-disperser-targets

Roman WFI grism, **targets mode**: a list of sky positions in, decontaminated 2D spectra, multi-roll stacks, 1D
spectra and redshifts out. This is the per-target chain of the Roman Disperser forward-model pipeline (the port of the
Euclid slitless forward model to Roman), packaged for use on flight data. Positions on the detector come from the
roman_disperser v0.8 optical model evaluated with roman_disperser's current position chain (SCA-local float32 trace,
float64 source positions; `rdt/geometry.py`).

Code plus small calibration tables. No images, spectra, catalogues or PSF caches are tracked.

## Quick start: coordinates in, spectra out (flight data)

```bash
cp scripts/env.flight.example.sh env.sh && source env.sh          # paths to the L2 files, the catalogue, the model data
python -m rdt.extract --ra 52.70000 --dec -52.60000 --id mytarget --out spectra/
python -m rdt.extract targets.csv --out spectra/ --nproc 6        # csv columns: id, ra, dec [deg]
```

```python
from rdt.extract import extract
r = extract(52.70000, -52.60000)      # r["wl"] [um], r["flam"], r["flam_err"] [1e-17 erg/s/cm2/A], r["sci"] (2D), ...
```

Per target: `<id>.fits` (SPEC1D table with the calibrated spectrum, all exposures and each PA; 2D stack, error, number of
exposures, subtracted contamination, 2D stack per PA), `<id>.png`, and one line in `summary.csv` (also for positions that
no exposure covers). The steps and caveats are in the docstring of `rdt/extract.py`:

- **Optical model**: the 2026-12 flight model (`rdt/optmodel`, polynomial trace + per-SCA chip distortion), the default
  for `SIM=flight`. `RDT_OPTMODEL=v0.8` selects the old one. The distortion polynomials are used only within 2500 px of a
  detector: farther out they fold distant sources back onto the chip.
- **Alignment**: one effective pointing per (exposure, SCA) from stars (`rdt.align`). The table of programme 1061 (A3128,
  324 frames) ships with the package. For any other data run `python -m rdt.align all` first and run the extraction from
  the directory with `align_poly.parquet`, or point `RDT_ALIGN` to it. Frames without an entry use the header pointing,
  which is off by ~1 px, with a warning.
- **Cleaning and stacking**: catalogue-based subtraction of the neighbours' orders 0/1/2 scaled per cutout, column-wise
  background, median stack (all, and per PA). Neighbours' emission lines are not modelled: check that a line is in both PAs.
- **Calibration**: in-flight sensitivity (about 0.69 of the pre-flight curve in F158) and an aperture correction that
  depends on the half-light radius.

This is a direct extraction. The joint forward-model solve described below (`rdt.targets_run`) is a separate, much slower route.

## What it does

```
targets.csv (id, ra, dec)
  │ rdt.targets_locate      every exposure × SCA where the order-1 trace lands (v0.8 model, orders 0/1/2 extents)
  │ rdt.targets_window      per (target, exposure, SCA): window = target trace box grown to the overlapping free
  │                         neighbours' boxes (+GROWPAD), window source list from the unit's catalogue table
  │ rdt.targets_solve       window bases (rdt.r3_bases_gpu: forward-rendered per-source, per-wavelength-bin models,
  │                         imaging stamps or analytic Sérsic + STPSF PSF) and the joint linear solve of the target's
  │                         windows across its units: free spectrum per source < MAGLIM, bilinear background, prior +
  │                         curvature, block-Jacobi CG, 3 clip passes  -> targets_out/<id>/{joint,models}.npz
  │ rdt.targets_redshift    χ² line scan on the joint-fit spectrum (diagnostic)
  │ rdt.targets_products    2D Data / contaminant model / decontaminated stacks (ivar | median | nw), joint 1D,
  │                         contamination flag, product.npz / product.png, summary.parquet
  └ rdt.targets_run         driver (resume, failures logged)

per-source multi-roll products (used for the XMM-LSS field, 86 units):
    rdt.xmm_stack           box-local rectification of every exposure along the trace, median/ivar/nw stack of the
                            decontaminated 2D, direct collapse to 1D with a size-dependent aperture (±2..12 px)
    rdt.zeuclid             redshift from the emission-line map: line candidates, 3σ+2σ counting, doublet-ratio
                            veto, resolution merge, separate-peak rule, multi-line preference; quality secure/tentative
    rdt.xmm_show_stack6     product figure (Data / decontaminated / line map, full-width 1D with lines and z)
    rdt.xmm_summary         two-page decontamination summary of one source
```

Full-SCA unit solves (every source of one exposure × SCA at once) use the same solver with the whole detector as the
window: `scripts/run_unit_full.sh`.

## Install

```bash
# 1. roman_disperser (GRS PIT) at main >= d283a67 (2026-11-07; provides optical_model_jax.trace_sca)
git clone https://github.com/roman-grs-pit/roman_disperser && pip install -e roman_disperser   # + hydrate its data
# 2. this package
pip install -e .
cp scripts/env.example.sh env.sh   # edit paths; source it before running
```

Python ≥ 3.12, jax 0.11.x. A CUDA jax in a second environment (`PYGPU`) makes the base builder ~10× faster; it is
optional. STPSF with `stpsf-data` is needed for analytic stamps and PSF kernels.

## Run

```bash
source env.sh
scripts/run_targets.sh work/ targets.csv --stack=median       # products in work/targets_out/<id>/
```

Everything the run produces or caches (per-unit source tables `r3_sources_<unit>.parquet`, empirical profiles,
window source lists, bases, products) lives in the work directory, which is the current directory of every module.
Site paths come from `rdt/config.py` (env `RDT_DATA_ROOT`, `SIM`, `XMM_ROOT`, `PYGPU`, ...); algorithm knobs are the
per-module environment variables listed in each module's docstring (`MAGLIM`, `CAL`, `GROW`, `GROWPAD`, `CURV_HY`,
`STACK`, `PRIOR_FRAC`, `MODELERR`, `NPASS`, `LINE_SN`, ...). Defaults are the values validated on the simulations.

## Data layers

`SIM=flight` reads MAST L2 files (`<E>_wfi<nn>_grism_cal.asdf`), one source catalogue (parquet) and, for the forward-model
route, one direct-image mosaic; the formats are in `rdt/flight.py`. `SIM=oct` reads romancal-style simulated L2 exposures
with F158 coadds and L4 catalogues alongside; `SIM=xmm` reads the XMM-LSS simulation and uses analytic stamps from the
truth catalogue.

Not implemented: emission lines of neighbours in the contamination model of `rdt.extract`; galaxy zeroth orders in the
forward-model route (only bright stars' orders 0/2); a sensitivity curve per SCA in the calibration of `rdt.extract` (the
single curve differs from the individual SCAs by -12 to +20 %).

## Geometry

`rdt.geometry` is the only place detector positions are computed: `PolyBackend` (flight model) and `V08Backend`; `Backend()`
returns the one in use. For `V08Backend`, `anchor` is the undispersed source
position (`optical_model_jax.get_sca_pos_f64`, float64), `shifts` the per-wavelength displacement from it
(`optical_model_jax.trace_sca`, the production renderer's arithmetic). `mode="legacy"` reproduces the old chain; the two
agree to < 5e-3 px (`tests/test_geometry_chain.py`). Conventions (1-indexed SCA pixels, dispersion along +y, model
frame transpose in one place) are in the module docstring.

## Provenance

Developed on the GRS PIT golden frames, the October 2026 four-roll simulation and the XMM-LSS simulation
(version 20261206). Validation on the latter (86 units, 7455 galaxies with F158 < 23, median stacks): 450 redshifts,
91% purity (secure 99%), Δz/(1+z) median +0.7e-3, scatter 0.8e-3.
