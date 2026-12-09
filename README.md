# roman-disperser-targets

Roman WFI grism, **targets mode**: a list of sky positions in, decontaminated 2D spectra, multi-roll stacks, 1D
spectra and redshifts out. This is the per-target chain of the Roman Disperser forward-model pipeline (the port of the
Euclid slitless forward model to Roman), packaged for use on flight data. Positions on the detector come from the
roman_disperser v0.8 optical model evaluated with roman_disperser's current position chain (SCA-local float32 trace,
float64 source positions; `rdt/geometry.py`).

Private; code only. No data, catalogues or PSF caches are tracked.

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
# 1. roman_disperser (GRS PIT, private) at main >= d283a67 (2026-11-07; provides optical_model_jax.trace_sca)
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

## Data layer and what flight data still need

`SIM=oct` reads romancal-style L2 exposures (`<E>/<E>_wfi<nn>_grism_cal.asdf`: data, err, dq, `meta.wcsinfo.roll_ref`,
`meta.pointing`) with F158 coadds and L4 catalogues alongside; `SIM=xmm` reads the XMM-LSS simulation and uses
analytic stamps from the truth catalogue. Flight data will use the `oct` layout. Not yet implemented, in order of need:

1. **Astrometric alignment** per (exposure, SCA): fit (ΔRA, ΔDec, ΔPA) from bright-star zeroth orders and trace
   cross-dispersion positions against the catalogue before building bases. The chain assumes the header pointing is
   exact (0.01° in PA = 0.15 px over a trace; 1 px = 11 Å).
2. Imaging stamps from the flight L3/L4 products (coadd + catalogue conventions of `forward_star.stamp_from_coadd`
   were set on the October 2026 simulation).
3. Galaxy zeroth orders (only bright stars' orders 0/2 are modelled).
4. Sensitivity and PSF caches matching the flight calibration (currently roman_disperser's vendored tables and STPSF).

## Geometry

`rdt.geometry.V08Backend` is the only place detector positions are computed. `anchor` is the undispersed source
position (`optical_model_jax.get_sca_pos_f64`, float64), `shifts` the per-wavelength displacement from it
(`optical_model_jax.trace_sca`, the production renderer's arithmetic). `mode="legacy"` reproduces the old chain; the two
agree to < 5e-3 px (`tests/test_geometry_chain.py`). Conventions (1-indexed SCA pixels, dispersion along +y, model
frame transpose in one place) are in the module docstring.

## Provenance

Developed on the GRS PIT golden frames, the October 2026 four-roll simulation and the XMM-LSS simulation
(version 20261206). Validation on the latter (86 units, 7455 galaxies with F158 < 23, median stacks): 450 redshifts,
91% purity (secure 99%), Δz/(1+z) median +0.7e-3, scatter 0.8e-3.
