#!/usr/bin/env bash
# Sets up FitBenchmarking with symbfitrs from PyPI and runs the comparison (about 5 hours).
#   ./run.sh [WORKDIR] [problem name filters...]
# Needs git, curl and Linux x86_64. SYMBFITRS=x.y.z picks the version.
# Use a new WORKDIR for a new version: finished problems are not run again.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mkdir -p "${1:-fitbench}" && cd "${1:-fitbench}" && pwd)
shift || true
cd "$work"
export PATH="$work/env/bin:$PATH" CONDA_PREFIX="$work/env" LD_LIBRARY_PATH="$work/ralfit-build/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

if [ ! -f ready ]; then
    rm -rf env fb ralfit ralfit-build
    [ -x bin/micromamba ] || curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj bin/micromamba
    MAMBA_ROOT_PREFIX="$work/mamba" bin/micromamba create -y -q -p "$work/env" --override-channels \
        -c mantid -c conda-forge python=3.11 mantid=6.15 gsl swig suitesparse \
        c-compiler cxx-compiler fortran-compiler cmake make pkg-config

    git clone -q https://github.com/fitbenchmarking/fitbenchmarking fb
    git -C fb checkout -q 67bbc42
    git -C fb apply "$here/fitbenchmarking.patch"
    pip install -q -e "./fb[aoclda,bumps,DFO,galahad,gofit,lmfit,minuit,nlopt]" pygsl pyceres

    pip install -q torch --index-url https://download.pytorch.org/whl/cpu
    export CPATH="$work/env/include:$work/env/include/suitesparse" LIBRARY_PATH="$work/env/lib"
    pip install -q "scikit-sparse<0.5"
    pip install -q theseus-ai --no-build-isolation

    git clone -q https://github.com/ralna/RALFit ralfit
    cmake -S ralfit/libRALFit -B ralfit-build >/dev/null
    # builds the library and its Python module, without the tests, which do not compile
    cmake --build ralfit-build --target ral_nlls -j4 >/dev/null
    cmake --build ralfit-build --target target >/dev/null
    touch ready
fi

pip install -q --only-binary=:all: "symbfitrs==${SYMBFITRS:-0.5.1}"
python -c 'import symbfitrs; print("symbfitrs", symbfitrs.__version__)'
cp "$here/symbfitrs_controller.py" fb/fitbenchmarking/controllers/
cp "$here/opts.ini" .
python "$here/run.py" "$@"
python "$here/report.py" | tee report.txt
