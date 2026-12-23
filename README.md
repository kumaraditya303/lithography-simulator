# Computational lithography with wheel variants

A small lithography simulator written with numpy and scipy, used to try out
[wheel variants](https://peps.python.org/pep-0825/) in uv. It computes the
image which a photomask prints on a wafer. The same code also runs with JAX
and PyTorch, on the CPU or an NVIDIA GPU.

**[Read the walkthrough](https://kumaraditya303.github.io/lithography-simulator/)**,
a page which explains the simulation and the result from the start.

![A mask of 64 nm contact holes, and its aerial image at best focus and 120 nm out of focus](docs/images/aerial-image.png)

## Result

With numpy and scipy wheels which share one OpenBLAS, the same script runs a
focus sweep 1.8× faster than with the wheels on PyPI.

![Time of a focus sweep and of one image with PyPI wheels, the shared OpenBLAS and MKL variants, and JAX and PyTorch on the CPU and on an RTX 2060](docs/images/benchmark-all.png)

JAX and PyTorch were timed in another session, on the same host with a
GeForce RTX 2060. Their speedups are against PyPI's numpy and scipy in that
session.

Two things make the variant wheels faster:

- **One OpenBLAS instead of two.** PyPI's numpy and scipy wheels each bundle
  their own OpenBLAS with its own thread pool, so the process has twice as many
  BLAS threads as CPUs. The variant wheels load one shared OpenBLAS. The
  eigensolves of the focus sweep take 132 ms instead of 1173 ms.
- **An x86-64-v3 build.** The variant wheels are compiled for CPUs with AVX2,
  which makes scipy's FFTs faster. PyPI's wheels can't assume AVX2, because
  they have to run on every x86-64 CPU.

With wheels which share one MKL, the focus sweep took 1790 ms in a later run,
against 1841 ms with the shared OpenBLAS and 3321 ms with PyPI's wheels.

Wheel variants are what let an installer pick builds like these on the
machines which support them. The variant wheels were built for this comparison
from the WheelNext forks and are not published; [`variants/`](variants) has
the build script. Measured on a 32-core AMD Threadripper with Linux. The
[report](docs/variant-benchmark.md) has the full numbers and how the wheels
were built.

## Run it

**The commands below don't reproduce the result above.** It needs the
`x8664v3_openblas64` wheels of numpy and scipy, which are not published and
have to be built locally first:

```sh
variants/build.sh   # needs conda, uv, git and unzip on Linux x86-64
uv venv --no-config --python 3.13
uv pip install --config-file variants/openblas64.toml numpy scipy scipy-openblas64
.venv/bin/python src/lithography.py --benchmark
```

The report describes [the build](docs/variant-benchmark.md#building-the-wheels-locally)
and the two workarounds in the
[install command](docs/variant-benchmark.md#reproducing-the-result). The
WheelNext index has `openblas` variants, but they bundle two OpenBLAS copies
like PyPI's wheels and are no faster, and those are what the commands below
install.

Needs uv 0.13.16 or later.

```sh
uv run --python 3.13 src/lithography.py --benchmark                          # WheelNext index wheels
uv run --python 3.13 --no-config --reinstall src/lithography.py --benchmark  # PyPI wheels
```

[`uv.toml`](uv.toml) makes uv take numpy and scipy from the WheelNext variant
index. `--no-config` switches back to PyPI, and `--reinstall` is needed on the
first run after switching, because uv reuses the script's environment.
`--help` lists the other options, such as `--mask`, `--focus-nm` and
`--output-dir`.

`--backend jax` or `--backend torch` runs the same simulation with JAX or
PyTorch, and `--compare-backends` times it against scipy:

```sh
SCIPY_ARRAY_API=1 uv run --no-config --python 3.13 --with jax \
  src/lithography.py --backend jax --compare-backends --device cpu
```

[numpy, JAX and PyTorch](docs/array-backends.md) has the commands for the GPU
and for PyTorch, and how the backends share one implementation.

### In a container

`capture_target.py` writes the variant properties of a machine to a file, and
the [`Dockerfile`](Dockerfile) installs the wheels for that machine, wherever
the image is built:

```sh
uv run capture_target.py > workstation.toml   # on the machine that runs the container
container build --tag lithography .           # with Apple's container
container run --rm lithography --self-test
```

[Containers](docs/containers.md) describes the file and building for another
architecture.

## How it works

![The source and lens give the TCC, the TCC gives the coherent modes, and the modes and the mask give the aerial image](docs/images/workflow.png)

1. Build the transmission cross-coefficient (TCC) matrix of the light source
   and the lens, with numpy's BLAS.
2. Find its 24 leading eigenvectors, the coherent modes, with scipy's LAPACK.
3. Filter the mask with each mode using scipy's FFT, and add up the
   intensities.

Steps 1 and 2 only depend on the optics, so a focus sweep repeats them for
every focus value. The [notebook](notebooks/lithography.ipynb) goes through
each step with figures. The model is not calibrated to a real process.

## More

- [Report](docs/variant-benchmark.md): the workflow, wheel variants and the
  full benchmark.
- [numpy, JAX and PyTorch](docs/array-backends.md): how one implementation
  runs on all three, and how its results are checked against numpy.
- [JAX wheel variants](docs/jax-variants.md): an experiment in selecting JAX's
  CUDA plugin with a variant, and SciPy against JAX on the CPU and a GPU.
- [PyTorch](docs/pytorch.md): SciPy against PyTorch on the CPU and a GPU, with
  the wheels from PyTorch's package indexes.
- [Containers](docs/containers.md): installing the wheel variants for one
  machine while building an image on another.
- [Feedback on wheel variants in uv](docs/uv-feedback.md): what got in the way
  while running this script.
- [Provenance](docs/provenance.md): the optical model is adapted from
  Terminal-Bench-Science under the Apache License 2.0.

## Development

```sh
# Tests; add --with jax --with torch to also test those backends
SCIPY_ARRAY_API=1 uv run --python 3.13 --no-project --with numpy==2.5.4 \
  --with scipy==1.18.1 --with array-api-compat==1.16.0 --with pytest \
  python -m pytest tests

# Notebook; SAVE_FIGURES=1 also rewrites the figures in docs/images
uv run --python 3.13 --with numpy==2.5.4 --with scipy==1.18.1 \
  --with array-api-compat==1.16.0 --with matplotlib --with jupyterlab \
  jupyter lab notebooks/lithography.ipynb

# Benchmark charts, from docs/data
uv run --python 3.13 docs/make_benchmark_chart.py

# Walkthrough pages in site/, published by .github/workflows/pages.yml
uv run --python 3.13 site/make_data.py
uv run --python 3.13 site/make_jax_data.py
uv run --python 3.13 site/make_torch_data.py
uv run --python 3.13 site/make_notebook.py
```

[`tests/reference_impl/`](tests/reference_impl/README.md) keeps the numpy-only
simulator from before JAX and PyTorch were added, and the tests compare every
backend with it.
