#!/usr/bin/env bash
# Install the two commits with the same Python and runtime dependencies.
set -euo pipefail

base=$1
candidate=$2
root=$3
python=$(uv run --no-sync python -c 'import sys; print(sys.executable)')
numpy_version=$(uv run --no-sync python -c 'import numpy; print(numpy.__version__)')
tqdm_version=$(uv run --no-sync python -c 'import tqdm; print(tqdm.__version__)')

mkdir -p "$root"
for side in base candidate; do
    rev=$base
    [[ $side == candidate ]] && rev=$candidate
    uv venv --python "$python" "$root/$side-env"
    venv_python="$root/$side-env/bin/python"
    uv pip install --python "$venv_python" "numpy==$numpy_version" "tqdm==$tqdm_version"
    # pypi:VERSION installs a released wheel instead (the gate's anchor run against a release).
    if [[ $rev =~ ^pypi:([0-9]+\.[0-9]+\.[0-9]+)$ ]]; then
        uv pip install --python "$venv_python" --no-deps "symbfitrs==${BASH_REMATCH[1]}"
        continue
    fi
    git worktree add --detach "$root/$side" "$rev"
    # Cargo fingerprints can reuse the same crate across checkouts with older source mtimes.
    CARGO_TARGET_DIR="$root/$side-target" uv pip install --no-cache --python "$venv_python" \
        --no-deps "$root/$side"
done
