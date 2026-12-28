#!/usr/bin/env bash
# Build one commit's wheel, or install the two builds with the same Python and runtime
# dependencies. The gate builds each commit once, so that the PR's build code never runs where
# the base's is built, and every runner times the same two wheels.
#   paired-builds.sh build REV base|candidate ROOT OUT_DIR
#   paired-builds.sh install ROOT BASE CANDIDATE   (each a wheel file or pypi:VERSION)
set -euo pipefail

action=$1
python=$(uv run --no-sync python -c 'import sys; print(sys.executable)')

if [[ $action == build ]]; then
    rev=$2 side=$3 root=$4 out=$5
    git worktree add --detach "$root/$side" "$rev"
    # Cargo fingerprints can reuse the same crate across checkouts with older source mtimes.
    CARGO_TARGET_DIR="$root/$side-target" uv build --wheel --no-cache --python "$python" \
        --out-dir "$out" "$root/$side"
    exit
fi

root=$2
numpy_version=$(uv run --no-sync python -c 'import numpy; print(numpy.__version__)')
tqdm_version=$(uv run --no-sync python -c 'import tqdm; print(tqdm.__version__)')
mkdir -p "$root"
for side in base candidate; do
    build=$3
    [[ $side == candidate ]] && build=$4
    uv venv --python "$python" "$root/$side-env"
    venv_python="$root/$side-env/bin/python"
    uv pip install --python "$venv_python" "numpy==$numpy_version" "tqdm==$tqdm_version"
    # pypi:VERSION installs a released wheel instead (the gate's anchor run against a release).
    if [[ $build =~ ^pypi:([0-9]+\.[0-9]+\.[0-9]+)$ ]]; then
        build="symbfitrs==${BASH_REMATCH[1]}"
    fi
    uv pip install --no-cache --python "$venv_python" --no-deps "$build"
done
