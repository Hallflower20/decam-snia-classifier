# shellcheck shell=bash
# Source this file (do not execute) to set up the SNANA simulation environment:
#     source scripts/sims/snana_env.sh
#
# All paths below are user-editable. Defaults match the PSC Vera layout:
#   SNANA_DATA   : root of the SNANA stack (SNANA build, deps, SNDATA_ROOT, model libs, sim output)
#   SNANA_PYENV  : conda prefix env embedded by snlc_sim.exe for PySEDMODEL (AGN GENMODEL)
# No secrets live here.

: "${SNANA_DATA:=/hildafs/projects/phy220048p/xhall/sn-classifier/snana}"
: "${SNANA_PYENV:=/hildafs/projects/phy220048p/share/envs/snana-py}"

export SNANA_DATA SNANA_PYENV
export SNANA_DIR="${SNANA_DIR:-$SNANA_DATA/SNANA}"                 # git clone of RickKessler/SNANA (built in place)
export SNDATA_ROOT="${SNDATA_ROOT:-$SNANA_DATA/SNDATA_ROOT}"       # Zenodo concept 4015325 (latest)
export PLASTICC_MODELS="${PLASTICC_MODELS:-$SNANA_DATA/PLASTICC_MODELS}"  # Zenodo 6672739 (PLAsTiCC models v4)
# Upstream DES-SN5YR inputs reference $PLASTICC_ROOT/model_libs_updates/SIMSED.*; PLASTICC_ROOT/model_libs_updates
# is a symlink to $PLASTICC_MODELS so both spellings resolve to the same v4 libraries.
export PLASTICC_ROOT="${PLASTICC_ROOT:-$SNANA_DATA/PLASTICC_ROOT}"
export DES_SN5YR_DIR="${DES_SN5YR_DIR:-$SNANA_DATA/DES-SN5YR}"     # sparse clone of des-science/DES-SN5YR
export PATH_SNDATA_SIM="${PATH_SNDATA_SIM:-$SNANA_DATA/SIMOUT}"    # where snlc_sim.exe writes GENVERSION dirs
export SNANA_DEPS="${SNANA_DEPS:-$SNANA_DATA/deps}"                # locally built cfitsio

export PATH="$SNANA_DIR/bin:$SNANA_DIR/util:$PATH"
export LD_LIBRARY_PATH="$SNANA_DEPS/lib:$SNANA_PYENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# PySEDMODEL (gensed_AGN.py / gensed_base.py) is imported from $SNANA_DIR/src by the embedded interpreter
# (libpython from $SNANA_PYENV via rpath; PYTHONHOME is deliberately NOT set so system python keeps working).
export PYTHONPATH="$SNANA_DIR/src${PYTHONPATH:+:$PYTHONPATH}"
# snlc_sim.exe is single-threaded; keep numpy in the embedded interpreter single-threaded too.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

_snana_env_check() {
  local ok=1 p
  for p in "$SNANA_DIR/bin/snlc_sim.exe" "$SNDATA_ROOT" "$PLASTICC_MODELS" "$PATH_SNDATA_SIM"; do
    [ -e "$p" ] || { echo "snana_env.sh: missing $p" >&2; ok=0; }
  done
  [ $ok = 1 ] && echo "snana_env.sh: SNANA_DIR=$SNANA_DIR SNDATA_ROOT=$SNDATA_ROOT PATH_SNDATA_SIM=$PATH_SNDATA_SIM"
}
[ -n "${SNANA_ENV_QUIET:-}" ] || _snana_env_check
