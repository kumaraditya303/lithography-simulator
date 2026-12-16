#!/usr/bin/env bash
# Installer-only reproduction of the wheel variant findings in
# docs/uv-feedback.md. Uses a throwaway uv cache and fresh environments.
# Usage: reproduce.sh [PYTHON]     (default: 3.14)
set -u
python=${1:-3.14}
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export UV_CACHE_DIR=$work/cache
cd "$work" || exit 1

pypi=https://pypi.org/simple
raw=https://pypi.anaconda.org/mgorny/simple/
hosted=https://wheelnext.github.io/variants-index/v0.2.0/
preview=(--preview-features wheel-variants)
pins=(numpy==2.5.4 scipy==1.18.1)

summary() { grep -E '^(numpy|scipy) |^error|^  cause|Selecting:|Skipping unsupp'; }

pip_case() {  # name, installer arguments...
    local name=$1; shift
    echo "## uv pip install: $name"
    uv venv -q --no-config --python "$python" "$name"
    uv pip install -v --no-config --python "$name/bin/python" \
        --only-binary :all: --default-index "$pypi" "$@" "${pins[@]}" 2>&1 | summary
    [ -d "$name"/lib/python*/site-packages/numpy ] &&
        "$name/bin/python" "$here/probe.py"
}

script_case() {  # description, uv run arguments...
    echo "## uv run: $1"; shift
    uv run --no-config --python "$python" "$@" probe.py 2>&1 | summary
}

uv --version
pip_case ordinary
pip_case raw "${preview[@]}" --index "$raw"
pip_case hosted "${preview[@]}" --index "$hosted"
pip_case hosted-no-preview --index "$hosted"

cp "$here/probe.py" probe.py
script_case "ordinary"
script_case "variant flags, existing ordinary environment" \
    "${preview[@]}" --index "$hosted"
script_case "variant flags and --reinstall" \
    "${preview[@]}" --index "$hosted" --reinstall
script_case "ordinary, existing variant environment"

echo "## uv lock --script with inline variant settings"
cp "$here/../lithography_variants.py" locked.py
uv lock --python "$python" --script locked.py 2>&1 | summary
