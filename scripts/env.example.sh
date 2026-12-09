# Site environment for roman-disperser-targets. Copy to env.sh, edit, then `source env.sh`.
# --- roman_disperser (GRS PIT) and its vendored data
export ROMAN_DISPERSER_DATA=/path/to/roman_disperser/data      # Roman_grism_OpticalModel_v0.8.yaml, sensitivities/
export STPSF_PATH=/path/to/stpsf-data; export WEBBPSF_PATH="$STPSF_PATH"
# roman_disperser checkout at main >= d283a67 (trace_sca); put its src first so an older installed copy is shadowed
export PYTHONPATH=/path/to/roman_disperser/src:/path/to/roman-disperser-targets${PYTHONPATH:+:$PYTHONPATH}
# --- data layer
export SIM=oct                                # oct: romancal-style L2 dir (flight-like); xmm: XMM-LSS simulation
export RDT_DATA_ROOT=/path/to/exposures       # SIM=oct: <E>/<E>_wfi<nn>_grism_cal.asdf + r*/*_f158_{cat.parquet,coadd.asdf}
# export XMM_ROOT=/path/to/sims-36            # SIM=xmm
# --- interpreters
export PYGPU=/path/to/cuda-env/bin/python     # base builder; defaults to the current interpreter (CPU jax, ~10x slower)
export XLA_PYTHON_CLIENT_PREALLOCATE=false
