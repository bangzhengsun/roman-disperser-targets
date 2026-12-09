#!/bin/bash
# Coordinates -> spectra for a list of targets.  usage: scripts/run_targets.sh <workdir> <targets.csv> [--stack median] [--force]
# targets.csv columns: id, ra, dec (deg). Run from anywhere; `source env.sh` first. All caches and products land in <workdir>.
set -e; W=$1; T=$(realpath $2); shift 2; mkdir -p $W; cd $W
python -m rdt.targets_run $T "$@"
