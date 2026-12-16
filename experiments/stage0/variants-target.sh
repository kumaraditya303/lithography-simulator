#!/usr/bin/env bash
# Installer experiments with --variants-target (uv 0.13.16 or later), backing
# findings 1, 3, 4 and 5 in docs/uv-feedback.md. Uses a throwaway uv cache.
# A target file replaces CPU detection, so this runs on any x86-64 Linux host:
# the v4 + MKL wheels are installed but never imported on purpose, except in
# the last case, which fails at import before any AVX-512 code runs.
# Usage: variants-target.sh [PYTHON]     (default: 3.14)
set -u
python=${1:-3.14}
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export UV_CACHE_DIR=$work/cache
cd "$work" || exit 1

hosted=https://wheelnext.github.io/variants-index/v0.2.0/
variant_args=(--no-config --preview-features wheel-variants --index "$hosted")
pins=(numpy==2.5.4 scipy==1.18.1)

cat > v4-mkl.toml <<'EOF'
[x86_64]
level = ["v4", "v3", "v2", "v1"]

[blas_lapack]
provider = ["mkl", "openblas"]
EOF
cat > v3-openblas.toml <<'EOF'
[x86_64]
level = ["v3", "v2", "v1"]

[blas_lapack]
provider = ["openblas"]
EOF
cat > mkl-only-namespace.toml <<'EOF'
[blas_lapack]
provider = ["mkl", "openblas"]
EOF

uv --version
echo "## Help text mentions --variants-target"
uv pip install --help | grep -c -- --variants-target
uv run --help | grep -c -- --variants-target

uv venv -q --no-config --python "$python" dry
for target in v4-mkl v3-openblas mkl-only-namespace; do
    echo "## uv pip install --dry-run, target $target"
    uv pip install -v --dry-run --python dry/bin/python --only-binary :all: \
        --default-index https://pypi.org/simple "${variant_args[@]}" \
        --variants-target "$target.toml" "${pins[@]}" 2>&1 |
        grep -E 'Selecting:|Skipping unsupp|^ \+ |^error'
done

echo "## uv pip install, target v4-mkl: installed packages and missing libraries"
uv venv -q --no-config --python "$python" mkl
uv pip install -q --python mkl/bin/python --only-binary :all: \
    --default-index https://pypi.org/simple "${variant_args[@]}" \
    --variants-target v4-mkl.toml "${pins[@]}"
uv pip list --python mkl/bin/python 2>/dev/null | tail -n +3
site=$(echo mkl/lib/python*/site-packages)
for extension in "$site"/numpy/linalg/_umath_linalg*.so "$site"/scipy/linalg/_flapack*.so; do
    echo "${extension#"$site"/}"
    ldd "$extension" | grep 'not found'
done

cp "$here/probe.py" probe.py
echo "## uv run, target v3-openblas"
uv run -q --python "$python" "${variant_args[@]}" --variants-target v3-openblas.toml \
    probe.py 2>&1
echo "## uv run, same script, target changed to v4-mkl"
UV_VARIANTS_TARGET=v4-mkl.toml uv run -q --python "$python" "${variant_args[@]}" \
    probe.py 2>&1
echo "## uv run, new script, target v4-mkl"
cp probe.py fresh.py
UV_VARIANTS_TARGET=v4-mkl.toml uv run -q --python "$python" "${variant_args[@]}" \
    fresh.py 2>&1 | grep -E 'Error|error' | tail -2
