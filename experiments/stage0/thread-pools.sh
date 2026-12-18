#!/usr/bin/env bash
# Show that NumPy and SciPy each bundle and load their own OpenBLAS, with the
# ordinary PyPI wheels and with the OpenBLAS wheel variants. Backs
# docs/openblas-thread-pools.md. Linux x86-64; uv 0.13.16 or later. Uses a
# throwaway uv cache and changes nothing else.
# Usage: thread-pools.sh [PYTHON]     (default: 3.14)
set -u
python=${1:-3.14}
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export UV_CACHE_DIR=$work/cache
cd "$work" || exit 1

pins=(numpy==2.5.4 scipy==1.18.1 threadpoolctl==3.6.0)
variant_args=(--preview-features wheel-variants
    --index https://wheelnext.github.io/variants-index/v0.2.0/
    --default-index https://pypi.org/simple)
# A target file, so that the OpenBLAS variant is chosen on any x86-64 host.
cat > openblas.toml <<'EOF'
[x86_64]
level = ["v3", "v2", "v1"]

[blas_lapack]
provider = ["openblas"]
EOF

uv --version
uv venv -q --no-config --python "$python" pypi
uv pip install -q --no-config --python pypi/bin/python --only-binary :all: "${pins[@]}"
uv venv -q --no-config --python "$python" variant
uv pip install -q --no-config --python variant/bin/python --only-binary :all: \
    "${variant_args[@]}" --variants-target openblas.toml "${pins[@]}"

for env in pypi variant; do
    site=$(echo "$env"/lib/python*/site-packages)
    echo "## $env: BLAS libraries linked by the LAPACK extensions"
    for extension in "$site"/numpy/linalg/_umath_linalg*.so "$site"/scipy/linalg/_flapack*.so; do
        echo "${extension#"$site"/}"
        ldd "$extension" | grep -i blas | sed "s|$work/||"
    done
    echo "## $env: LAPACK symbol each extension calls"
    nm -D --undefined-only "$site"/numpy/linalg/_umath_linalg*.so | grep -o 'scipy_dgeev_[0-9_]*$'
    nm -D --undefined-only "$site"/scipy/linalg/_flapack*.so | grep -o 'scipy_dgeev_[0-9_]*$'
    echo "## $env: thread pools"
    "$env"/bin/python -I "$here/thread_pools.py"
    echo "## $env: thread pools, OPENBLAS_NUM_THREADS=2"
    OPENBLAS_NUM_THREADS=2 "$env"/bin/python -I "$here/thread_pools.py" | grep -E 'threads'
done
echo "## Same file names, different files"
sha256sum {pypi,variant}/lib/python*/site-packages/*.libs/*openblas* | sed 's|/lib/python[^/]*/site-packages/| |'
