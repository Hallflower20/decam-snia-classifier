#!/bin/bash
# Reproducible no-sudo build of the SNANA stack used for DECam-ELAsTiCC v1 (what was run on PSC Vera, 2026-12-01).
#   bash scripts/sims/build_snana.sh            # uses paths from snana_env.sh
# Steps: (1) cfitsio from HEASARC source into $SNANA_DEPS, (2) clone RickKessler/SNANA, (3) configure with
# CFITSIO_DIR, GSL_DIR=/usr (system gsl 2.5 -> enables GSL_INTERP_STEFFEN) and the snana-py conda env for the
# embedded Python (USE_PYTHON, needed by the PySEDMODEL AGN GENMODEL), (4) make (serial: the Fortran modules race
# under -j). Downloads (SNDATA_ROOT, PLAsTiCC v4 libs, DES-SN5YR inputs) are done by fetch_snana_inputs.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export SNANA_ENV_QUIET=1
# shellcheck source=/dev/null
source "$HERE/snana_env.sh"
SNANA_REF="${SNANA_REF:-b8c70e423415099c49e08ae5a6f68bc2792308c8}"   # commit built on 2026-12-01 (v12_02g-76)
CFITSIO_URL="${CFITSIO_URL:-https://heasarc.gsfc.nasa.gov/FTP/software/fitsio/c/cfitsio-4.7.0.tar.gz}"
mkdir -p "$SNANA_DEPS/src" "$SNANA_DATA/downloads/cfitsio" "$SNANA_DATA/logs"

if [ ! -e "$SNANA_DEPS/lib/libcfitsio.so" ]; then
  tgz="$SNANA_DATA/downloads/cfitsio/$(basename "$CFITSIO_URL")"
  [ -e "$tgz" ] || wget -q -O "$tgz" "$CFITSIO_URL"
  tar xzf "$tgz" -C "$SNANA_DEPS/src"
  (cd "$SNANA_DEPS"/src/cfitsio-*/ && ./configure --prefix="$SNANA_DEPS" --disable-curl && make -j8 && make install)
fi

[ -d "$SNANA_DIR/.git" ] || git clone https://github.com/RickKessler/SNANA.git "$SNANA_DIR"
git -C "$SNANA_DIR" checkout -q "$SNANA_REF"

[ -e "$SNANA_PYENV/bin/python" ] || {
  conda create -y -p "$SNANA_PYENV" -c conda-forge --override-channels python=3.11 pip
  "$SNANA_PYENV/bin/python" -m pip install numpy scipy astropy pyyaml matplotlib pandas
}

export PATH="$SNANA_PYENV/bin:/usr/bin:$PATH" CPATH="$SNANA_DEPS/include" GSL_DIR=/usr
export VERSION_LIBPYTHON="python$("$SNANA_PYENV/bin/python" -c 'import sys;print(f"{sys.version_info[0]}.{sys.version_info[1]}")')"
cd "$SNANA_DIR"
autoreconf -fi
PYTHON="$SNANA_PYENV/bin/python" CFITSIO_DIR="$SNANA_DEPS" ./configure
cd src
make clean
./../util/set_Cpreproc_flags.py
make -j8 snlc_sim      # C only, safe in parallel
make                   # everything else, serial
ls -l ../bin
