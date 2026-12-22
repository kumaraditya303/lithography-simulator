# PyTorch

This is the historical report for the separate PyTorch implementation at
`3971ccf`. On `jax-xp`, all backends now use `src/simulator.py` and the single
`src/lithography.py` CLI with `--backend torch`. Use [the current instructions](jax-xp.md)
for this branch; the commands and measurements below describe the earlier code.

With the same coherent modes and masks, how do SciPy, PyTorch on the CPU and
PyTorch on a GPU compare? The `torch` wheels are the ones from the package
indexes named on [pytorch.org](https://pytorch.org/get-started/locally/).
Nothing was repackaged, and no wheel variants are involved.

Results:

- The PyTorch propagation agrees with SciPy to 7e-16 on the CPU and with
  CUDA 13.4 on a GPU.
- Per image at 1024 px, PyTorch is 3.0 times faster than SciPy on the CPU and
  13.9 times faster on an RTX 2060.
- With the modes also built by PyTorch, a 16-value focus sweep at 512 px is
  2.8 times faster on the CPU and 7.3 times on the GPU.

Measured on 22 December 2026: Linux x86-64, 64 logical CPUs, two GeForce RTX
2060 (6 GiB, SM 7.5), NVIDIA driver 615.71.10 (CUDA 13.4), CPython 3.13.18,
uv 0.14.0, torch 2.16.0, NumPy 2.5.4, SciPy 1.18.1.

## Installing

PyTorch publishes one build of `torch` for the CPU and one for each CUDA
version, under the same package name. Each has its own index, and the selector
on pytorch.org gives the index to use. This host's driver supports CUDA 13.4.

```sh
uv venv --no-config --python 3.13 .venv-torch-cu134
uv pip install --no-config --python .venv-torch-cu134/bin/python --only-binary :all: \
    numpy==2.5.4 scipy==1.18.1 pytest
uv pip install --no-config --python .venv-torch-cu134/bin/python --only-binary :all: \
    --index-url https://download.pytorch.org/whl/cu134 torch
```

| Index | Version installed | Packages with torch | Environment size |
|---|---|---|---|
| `https://download.pytorch.org/whl/cpu` | `2.16.0+cpu` | 10 | 1.0 GB |
| `https://download.pytorch.org/whl/cu134` | `2.16.0+cu134` | 31 | 5.3 GB |

The sizes include NumPy, SciPy and pytest. The 21 extra packages of the CUDA
build are NVIDIA runtime wheels and tools which use them.

`uv run` does the same in one command, with `torch` from the named index and
NumPy and SciPy from PyPI:

```sh
uv run --no-config --index https://download.pytorch.org/whl/cpu \
    src/lithography_torch.py --benchmark --device cpu
uv run --no-config --reinstall-package torch --index https://download.pytorch.org/whl/cu134 \
    src/lithography_torch.py --benchmark --device cuda
```

Two things to know:

- Without `--index`, uv takes `torch` from PyPI. On Linux that resolves to a
  CUDA 13.2 build with its NVIDIA runtime wheels, also on a machine with no
  GPU. It was not installed or timed here.
- `uv run` keeps one environment for the script. `torch==2.16.0` is satisfied
  by whichever build is already in it, so running again with another index
  changes nothing, and nothing warns: the script ran on the CPU with the
  `cu134` index named. `--reinstall-package torch` makes uv install the build
  from the new index. `--refresh-package torch` does not.

The timings below are from the two environments made with `uv pip install`.

## What was added

- [`src/simulator_torch.py`](https://github.com/kumaraditya303/lithography-simulator/blob/3971ccf/src/simulator_torch.py) is the propagation
  step written with PyTorch: filter the mask with each coherent mode and add
  up the intensities. It uses float64 and complex128. Nothing is compiled. It
  transforms one mode at a time, as the SciPy code does.
- [`src/lithography_torch.py`](https://github.com/kumaraditya303/lithography-simulator/blob/3971ccf/src/lithography_torch.py) is a second
  script, with `torch==2.16.0` added to the pins of `lithography.py`.
  [`lithography.py`](../src/lithography.py) is unchanged and does not import
  PyTorch.
- By default the coherent modes are still built on the CPU by NumPy's BLAS and
  SciPy's partial eigensolve. `build_modes()` in `simulator_torch.py` builds
  them with PyTorch instead (`setup="torch"`): the TCC in one matrix product
  over all source points, and `torch.linalg.eigh`, which computes every
  eigenvector where SciPy is asked for the leading 25 only.

`--device` is `cpu`, `cuda` or `auto`. `cuda` fails if this build of PyTorch
has no usable CUDA device, and `auto` falls back to the CPU and prints the
reason.

## Agreement with SciPy

Whole images are compared at the tolerance of the existing tests
(`rtol=1e-8`, `atol=1e-10`). The largest differences in the benchmark:

| Environment | Device | Largest absolute error | Relative L2 error |
|---|---|---|---|
| `2.16.0+cpu` | CPU | 4.4e-16 | 6.6e-16 |
| `2.16.0+cu134` | RTX 2060 | 2.8e-16 | 2.7e-16 |

[`tests/test_simulator_torch.py`](https://github.com/kumaraditya303/lithography-simulator/blob/3971ccf/tests/test_simulator_torch.py) passes in
both environments: 37 tests with the CUDA build, and 21 with the CPU build,
where the 16 CUDA cases are skipped. It covers the same cases as the JAX
tests, without the jit and eager pair, since nothing is compiled.

## Timings

The medians are recorded in
[`data/torch-benchmark.json`](data/torch-benchmark.json).

Milliseconds per image, median of 5 passes over four 0/1 masks imaged through
the same 24 modes, in float64. Building the modes is not included. For PyTorch
the inputs and the result stay on the device. Each figure is the median of
three runs. PyTorch used 32 CPU threads, its default on this host.

| Backend | 512 px | Speedup over SciPy | 1024 px | Speedup over SciPy |
|---|---|---|---|---|
| SciPy, 1 FFT worker | 131 | 1.0× | 608 | 1.0× |
| PyTorch CPU, 32 threads | 68 | 1.9× | 204 | 3.0× |
| PyTorch CUDA 13.4, RTX 2060 | 13.2 | 10.0× | 43.9 | 13.9× |

The SciPy row is from the CPU environment. In the GPU environment SciPy took
131 ms and 606 ms.

Copying each mask to the GPU and each image back adds about 1 ms per image at
512 px and 3 to 4 ms at 1024 px.

The first image also pays for copying the modes, and on the GPU for starting
CUDA:

| First image, ms | PyTorch CPU | PyTorch CUDA 13.4 |
|---|---|---|
| 512 px | 70 | 88 |
| 1024 px | 208 | 55 |

The [JAX report](jax-variants.md) gives 37 and 193 ms per image on the CPU and
12 and 39 ms on the GPU. Those were measured earlier the same day and not
alongside these runs.

### Focus sweep

16 focus values at 512 px, one mask, milliseconds per
sweep, median of 5 sweeps after the first:

| Modes built by | Propagation by | Device | Sweep | Of which modes | Speedup |
|---|---|---|---|---|---|
| SciPy | SciPy, 1 FFT worker | CPU | 3195 | 1339 | 1.0× |
| SciPy | PyTorch | CPU | 3829 | 1621 | 0.8× |
| SciPy | PyTorch | RTX 2060 | 2499 | 2237 | 1.3× |
| PyTorch | PyTorch | CPU | 1152 | 208 | 2.8× |
| PyTorch | PyTorch | RTX 2060 | 438 | 220 | 7.3× |

- Each figure is the median of two runs per environment. The SciPy row is from
  the CPU environment; in the GPU environment it took 3172 ms.
- The images agree with the all-SciPy sweep to 6e-16.
- With SciPy's modes on the CPU, the sweep is slower than SciPy alone. The
  propagation took about 136 ms per image there, against 68 ms in the
  per-image benchmark.
- The all-PyTorch sweep on the CPU varied: single sweeps took 911 to 1324 ms,
  and the first sweep, about 830 ms, was faster than the median. On the GPU
  the first sweep took about 590 ms.
- Not timed: a sweep at 1024 px, and `torch` from PyPI.

### Variation between runs

- The per-image figures come from three runs of each environment, taken in
  turn. Across the three, PyTorch took 13.0 to 13.9 ms at 512 px and 43.8 to
  43.9 ms at 1024 px on the GPU, and 66 to 71 ms and 199 to 205 ms on the CPU.
- The focus sweep was run twice per environment. The GPU figures agreed within
  1%, and the CPU figures within 9%.
