#!/bin/bash
# Build x86-64-v3 variant wheels of NumPy and SciPy which do not bundle their
# BLAS, and put them in a local package index.
#
#   variants/build.sh                  # x8664v3_openblas64, both packages
#   BLAS=mkl variants/build.sh         # x8664v3_mkl, both packages
#   BLAS=mkl variants/build.sh scipy   # one package
#
# The two packages share one library: libscipy_openblas64_.so from the
# scipy-openblas64 wheel, or libmkl_rt.so.2 from the mkl wheel.
# Needs conda, uv, git and unzip. The compilers come from a conda environment made
# from environment.yml in variants/work/env, and CPython 3.13 from uv.
# Everything is written to variants/work/.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
work=$here/work
env=$work/env
blas=${BLAS:-openblas64}
mkl_version=2026.3.0   # the mkl-devel release both packages are built against

declare -A branch=([numpy]=2.5.4-variants [scipy]=wheel-variants)
declare -A commit=([numpy]=4a086c132 [scipy]=a59cf7645)
declare -A args=([numpy]="-Ccompile-args=-v" [scipy]="-Ccompile-args=-v")
case $blas in
  openblas64) args[numpy]="-Csetup-args=-Duse-ilp64=true ${args[numpy]}" ;;
  mkl) ;;
  *) echo "BLAS must be openblas64 or mkl" >&2; exit 1 ;;
esac

case $blas in   # start of the shared library's name, its directory from site-packages
  openblas64) library=libscipy_openblas64_.so location=scipy_openblas64/lib ;;
  mkl) library=libmkl_rt.so location=../.. ;;   # <prefix>/lib, from the mkl wheel
esac

# fix_run_paths WHEEL: point the wheel's extension modules at the shared library.
# The build leaves a run path which is only right for modules two directories
# below site-packages. This sets the run path of every module linked to the
# library to the relative path of the library's directory, keeps any path to
# the wheel's own bundled libraries, and removes the build's run path from the
# other modules. Runs in the build environment, which has patchelf.
fix_run_paths() {
  local wheel=$1 tmp root module old new up needed
  tmp=$(mktemp -d)
  cp "$wheel" "$tmp/$(basename "${wheel%-*}").whl"   # `wheel` rejects a variant label
  python -m wheel unpack -d "$tmp/tree" "$tmp"/*.whl
  root=$(echo "$tmp"/tree/*)
  while read -r module; do
    old=$(patchelf --print-rpath "$module")
    new=$(tr : '\n' <<<"$old" | { grep '\.libs$' || true; } | paste -sd:)
    needed=$(patchelf --print-needed "$module")   # not piped: grep -q ends a pipe early
    if grep -q "^$library" <<<"$needed"; then
      up=$(dirname "${module#"$root"/}" | sed 's|[^/]\+|..|g')
      new=${new:+$new:}\$ORIGIN/$up/$location
    fi
    if [ -z "$new" ]; then
      patchelf --remove-rpath "$module"
    elif [ "$new" != "$old" ]; then
      patchelf --set-rpath "$new" "$module"
    fi
  done < <(find "$root" -name '*.so')
  mkdir "$tmp/packed"
  python -m wheel pack -d "$tmp/packed" "$root"   # rewrites RECORD
  mv "$tmp"/packed/*.whl "$wheel"
  rm -r "$tmp"
}

# make_index: a local package index of the wheels. Each package gets
# index/<name>/index.html, which lists its wheel and <name>-<version>-variants.json,
# the file an installer reads to choose between variants. That file is the
# wheel's own variant.json, which is enough with one variant per version.
make_index() {
  local wheel name version dir file
  rm -rf "$out/index"
  for wheel in "$out"/wheels/*.whl; do
    IFS=- read -r name version _ <<<"$(basename "$wheel")"
    dir=$out/index/$name
    mkdir -p "$dir"
    cp "$wheel" "$dir/"
    unzip -p "$wheel" '*.dist-info/variant.json' >"$dir/$name-$version-variants.json"
    {
      echo '<!DOCTYPE html><html><body>'
      for file in "$dir"/*.whl "$dir"/*.json; do
        printf '<a href="%s#sha256=%s">%s</a><br>\n' \
          "$(basename "$file")" "$(sha256sum "$file" | cut -d' ' -f1)" "$(basename "$file")"
      done
      echo '</body></html>'
    } >"$dir/index.html"
  done
}

out=$work/$blas
mkdir -p "$out/wheels"
conda=${CONDA_EXE:-$(command -v conda)}
[ -d "$env" ] || "$conda" env create -q -p "$env" -f "$here/environment.yml"

for pkg in "${@:-numpy scipy}"; do for pkg in $pkg; do
  src=$work/$pkg
  if [ ! -d "$src" ]; then
    git clone -q --branch "${branch[$pkg]}" --depth 1 --recurse-submodules \
      --shallow-submodules "https://github.com/wheelnext/$pkg" "$src"
    [[ $(git -C "$src" rev-parse HEAD) == "${commit[$pkg]}"* ]] ||
      echo "warning: $pkg is not at ${commit[$pkg]}, the patch may not apply" >&2
    git -C "$src" apply "$here/patches/$pkg.patch"
  fi
  git -C "$src" clean -qfdx   # outputs of a previous build
  set +e   # the subshell is not part of a || list, so that its own -e works
  (
    set -e
    cd "$src"
    set +u   # conda's activation scripts read unset variables
    source "$("$conda" info --base)/etc/profile.d/conda.sh"
    conda activate "$env"
    set -u
    # Keep conda's compilers, but not its flags: they add a run path to the
    # conda environment and an older CPU baseline.
    unset CFLAGS CXXFLAGS CPPFLAGS FFLAGS FORTRANFLAGS LDFLAGS \
      DEBUG_CFLAGS DEBUG_CXXFLAGS DEBUG_CPPFLAGS DEBUG_FFLAGS DEBUG_FORTRANFLAGS
    uv venv --no-config -q --seed --python 3.13 .venv-build
    source .venv-build/bin/activate
    # build-variants.sh runs `pip config set`: keep it out of the real pip
    # configuration. auditwheel finds libgfortran through LD_LIBRARY_PATH.
    export HOME=$work/home LD_LIBRARY_PATH=$env/lib
    export BLAS=$blas X8664=v3 MKL_VERSION=$mkl_version
    mkdir -p "$HOME"
    bash build-variants.sh ${args[$pkg]}
    pip install -q wheel
    fix_run_paths wheelhouse/*.whl
  ) >"$work/$pkg-$blas-build.log" 2>&1
  status=$?
  set -e
  [ "$status" = 0 ] || {
    echo "$pkg build failed, see $work/$pkg-$blas-build.log" >&2; exit 1; }
  cp "$src"/wheelhouse/*.whl "$out/wheels/"
done; done

make_index
ls "$out"/index/*/
