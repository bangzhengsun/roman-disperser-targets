"""Site configuration: paths and interpreters, all overridable by environment variables.

Only *where things are* lives here. Algorithm knobs stay as the per-module environment variables documented in each
module's docstring (MAGLIM, CAL, GROW, GROWPAD, CURV_HY, STACK, ...).

Data layers (``SIM``):
  oct  -- romancal-style L2 files ``<E>/<E>_wfi<nn>_grism_cal.asdf`` with imaging coadds + L4 catalogues alongside
          (``r*/*_f158_cat.parquet``, ``*_f158_coadd.asdf``); pointing (10, 0, roll_ref). This is the layout closest to
          flight data: the input to ``targets_locate`` is a directory of such exposures.
  xmm  -- the roman_disperser XMM-LSS simulation: ``out_l2/<E>/grism_<E>_detSCA<nn>_l2.asdf``, pointing from the
          ``WFICENRA/WFICENDEC/WFICENPA`` header cards, analytic (truth-catalogue) stamps.
"""
import os, sys

PKG = os.path.dirname(os.path.abspath(__file__))

SIM = os.environ.get("SIM", "oct")
#: root of the romancal-style exposures (SIM=oct and, later, flight data)
OCT_ROOT = os.environ.get("RDT_DATA_ROOT", "/mnt/Data_Analysis_1/GRS_Roman-sim/Roman_grism_sims")
#: root of the XMM-LSS simulation run (contains out_l2/ and out_model/)
XMM_ROOT = os.environ.get("XMM_ROOT", "/mnt/hamstar_data01/roman_grs_sims/20261201_xmm-lss-fixes1/sims-36")
XMM_CATALOGS = os.environ.get("XMM_CATALOGS", os.path.join(os.path.dirname(XMM_ROOT), "catalogs"))
XMM_CAT = os.environ.get("XMM_CAT", os.path.join(XMM_CATALOGS, "metadata.parquet"))
DATA_ROOT = XMM_ROOT if SIM == "xmm" else OCT_ROOT   # SIM=flight: OCT_ROOT (= RDT_DATA_ROOT) is the directory of MAST L2 files, see rdt/flight.py

#: interpreter used for the base builder (``rdt.r3_bases_gpu``); a CUDA-enabled jax makes it ~10x faster, but the
#: same interpreter works (CPU jax). Must be able to ``import rdt`` and the roman_disperser used here (PYTHONPATH).
PYGPU = os.environ.get("PYGPU", sys.executable)

#: spectral templates / wavelength grid of the solve (wl_A), shipped with the package
TEMPLATES = os.environ.get("RDT_TEMPLATES", os.path.join(PKG, "data", "r3_templates.npz"))
#: disk cache of raw STPSF images (regenerable)
STPSF_CACHE = os.environ.get("RDT_STPSF_CACHE", os.path.expanduser("~/.cache/rdt/stpsf"))
#: roman_disperser workbench with ``grism_dispersion.py`` (only for the aXe-conf backend; optional)
AXE_WORKBENCH = os.environ.get("RDT_AXE_WORKBENCH", "")
