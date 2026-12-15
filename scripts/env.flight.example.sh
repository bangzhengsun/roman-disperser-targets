# Environment for flight data (rdt.extract). Copy to env.sh, edit, then `source env.sh`.
export SIM=flight
export ROMAN_DISPERSER_DATA=/path/to/roman_disperser/data      # sensitivities/ (pre-flight curves) and optical_model/
export RDT_DATA_ROOT=/path/to/L2                               # <E>_wfi<nn>_grism_cal.asdf from MAST
export RDT_CATALOG=/path/to/catalog.parquet                    # ra, dec, segment_flux [nJy], fluxfrac_radius_50 [arcsec], ... (rdt/flight.py)
# export RDT_ALIGN=/path/to/align_poly.parquet                 # from `python -m rdt.align all`; not needed for programme 1061 (shipped)
# export RDT_IMAGE=/path/to/F158_sci.fits                      # only for the forward-model route (rdt.targets_run), also RDT_IMAGE_WHT / _ERR
export XLA_PYTHON_CLIENT_PREALLOCATE=false
