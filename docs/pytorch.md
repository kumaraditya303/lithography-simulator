# PyTorch

With the same coherent modes and masks, how do SciPy, PyTorch on the CPU and
PyTorch on a GPU compare? The `torch` wheels are the ones from the package
indexes named on [pytorch.org](https://pytorch.org/get-started/locally/).
Nothing was repackaged, and no wheel variants are involved.

Results:

- The PyTorch images agree with numpy to 5.6e-16 on the CPU and with
  CUDA 13.4 on a GPU.
- Per image at 1024 px, PyTorch is 2.5 times faster than SciPy on the CPU and
  11.1 times faster on an RTX 2060.
- With the modes also built by PyTorch, a 16-value focus sweep at 512 px is
  1.9 times faster on the CPU and 7.5 times on the GPU.

Measured on 23 December 2026: Linux x86-64 on an AMD Ryzen Threadripper 3970X
(32 cores, 64 threads), two GeForce RTX 2060 (6 GiB, SM 7.5), NVIDIA driver
615.71.10 (CUDA 13.4), CPython 3.13.18, uv 0.14.0, torch 2.16.0, NumPy 2.5.4,
SciPy 1.18.1, array-api-compat 1.16.0.

## Installing

PyTorch publishes one build of `torch` for the CPU and one for each CUDA
version, under the same package name. Each has its own index, and the selector
on pytorch.org gives the index to use. This host's driver supports CUDA 13.4.

```sh
uv venv --no-config --python 3.13 .venv-torch-cu134
uv pip install --no-config --python .venv-torch-cu134/bin/python --only-binary :all: \
    numpy==2.5.4 scipy==1.18.1 array-api-compat==1.16.0 pytest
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
SCIPY_ARRAY_API=1 uv run --no-config --with torch --index https://download.pytorch.org/whl/cpu \
    src/lithography.py --backend torch --compare-backends --device cpu
SCIPY_ARRAY_API=1 uv run --no-config --with torch --index https://download.pytorch.org/whl/cu134 \
    src/lithography.py --backend torch --compare-backends --device cuda
```

Two things to know:

- Without `--index`, uv takes `torch` from PyPI. On Linux that resolves to a
  CUDA 13.2 build with its NVIDIA runtime wheels, also on a machine with no
  GPU. It was not installed or timed here.
- When a script pins `torch==2.16.0` in its dependencies, `uv run` keeps one
  environment for it, and the pin is satisfied by whichever build is already
  in it. Running again with another index changes nothing, and nothing warns:
  the earlier PyTorch script ran on the CPU with the `cu134` index named.
  `--reinstall-package torch` makes uv install the build from the new index.
  `--refresh-package torch` does not.

The timings below are from the two environments made with `uv pip install`.

## What is compared

[`src/simulator.py`](../src/simulator.py) has one implementation of the
simulation for numpy, JAX and PyTorch, described in
[array-backends.md](array-backends.md). With `--backend torch` it runs with
PyTorch tensors, in float64 and complex128. By default nothing is compiled:
PyTorch runs each operation as it is called, and transforms one mode at a
time, as the SciPy code does. `--jit` compiles the same code with
`torch.compile`, timed [below](#torchcompile).

- `--compare-backends` times the propagation only. SciPy and PyTorch filter
  the same masks through the same 24 coherent modes, built by numpy's BLAS and
  SciPy's partial eigensolve.
- `--focus-sweep` builds new modes for every focus value, with SciPy or with
  PyTorch. PyTorch builds the TCC with matrix products over the source points,
  128 at a time, and `torch.linalg.eigh` computes every eigenvector, where
  SciPy is asked for the leading 25 only.

`--device` is `cpu`, `cuda` or `auto`. `cuda` fails if this build of PyTorch
has no usable CUDA device, and `auto` falls back to the CPU.

## Agreement with numpy

Every timed image is checked against the numpy image with `rtol=1e-14` and
`atol=1e-15` before a time is reported. The largest absolute difference in
these runs, on the CPU and the GPU together, was 5.6e-16.

[`tests/test_simulator_backends.py`](../tests/test_simulator_backends.py) and
[`tests/test_reference_impl.py`](../tests/test_reference_impl.py) run PyTorch
on the CPU, and on CUDA when there is a GPU, with and without `torch.compile`.
They cover the same cases as for JAX.

## Timings

The medians are recorded in
[`data/torch-benchmark.json`](data/torch-benchmark.json).

Milliseconds per image, median of 5 passes over four 0/1 masks imaged through
the same 24 modes, in float64. Building the modes is not included. For PyTorch
the inputs and the result stay on the device. Each figure is the median of
three runs. PyTorch used 32 CPU threads, its default on this host.

| Backend | 512 px | Speedup over SciPy | 1024 px | Speedup over SciPy |
|---|---|---|---|---|
| SciPy, 1 FFT worker | 116 | 1.0× | 534 | 1.0× |
| PyTorch CPU, 32 threads | 87.6 | 1.3× | 215 | 2.5× |
| PyTorch CUDA 13.4, RTX 2060 | 13.6 | 8.5× | 47.9 | 11.1× |

The SciPy row is from the CPU environment. In the GPU environment SciPy took
104 ms and 537 ms.

Copying each mask to the GPU and each image back adds 0.6 ms per image at
512 px and 4.4 ms at 1024 px.

The first image also pays for copying the modes, and on the GPU for starting
CUDA:

| First image, ms | PyTorch CPU | PyTorch CUDA 13.4 |
|---|---|---|
| 512 px | 147 | 87 |
| 1024 px | 171 | 60 |

The [JAX report](jax-variants.md#timings) has the same measurements for JAX.

### Focus sweep

16 focus values at 512 px, one mask, milliseconds per sweep, median of 5
sweeps after the first:

| Modes built by | Propagation by | Device | Sweep | Of which modes | Speedup |
|---|---|---|---|---|---|
| SciPy | SciPy, 1 FFT worker | CPU | 3387 | 1457 | 1.0× |
| SciPy | PyTorch | CPU | 4109 | 1543 | 0.8× |
| SciPy | PyTorch | RTX 2060 | 2446 | 2176 | 1.4× |
| PyTorch | PyTorch | CPU | 1791 | 315 | 1.9× |
| PyTorch | PyTorch | RTX 2060 | 453 | 231 | 7.5× |

- Each figure is the median of three runs per environment. The SciPy row is
  from the CPU environment; in the GPU environment it took 3370 ms.
- With SciPy's modes on the CPU, the sweep is slower than SciPy alone.
- The first sweep took 1805 ms on the CPU and 616 ms on the GPU.
- Not timed: a sweep at 1024 px, and `torch` from PyPI.

### torch.compile

`--jit` wraps the mode build and the propagation in `torch.compile`, with its
default settings. Each is traced as one graph, with the loops over source
batches and modes unrolled. Two changes were needed:

- PyTorch calls `torch.fft` directly. `scipy.fft` dispatches through uarray,
  which `torch.compile` cannot trace, and that split the propagation into 7
  graphs.
- The optical scalars are passed as tensors. As Python floats they are
  compiled in as constants, and a focus sweep recompiled for every focus
  value.

Milliseconds, median of three runs, measured as the tables above. The eager
column is from the same session, with the `torch.fft` change, and the range
of the three runs is in brackets:

| Measurement | Device | Eager | Compiled | Speedup |
|---|---|---|---|---|
| Per image, 512 px | CPU | 112 (78 to 125) | 57.6 (55.0 to 71.0) | 1.9× |
| Per image, 1024 px | CPU | 225 (222 to 235) | 131 (122 to 307) | 1.7× |
| Per image, 512 px | RTX 2060 | 13.6 | 12.0 | 1.13× |
| Per image, 1024 px | RTX 2060 | 47.9 | 42.3 | 1.13× |
| Focus sweep, 16 × 512 px | CPU | 1582 (1524 to 1705) | 876 (846 to 1626) | 1.8× |
| Focus sweep, 16 × 512 px | RTX 2060 | 454 | 418 | 1.09× |

- On the GPU the three runs agreed within 3%. On the CPU one compiled run in
  three was as slow as eager, at 1024 px and in the sweep.
- Of the sweep, the modes took 258 ms compiled and 308 ms eager on the CPU,
  and 224 ms and 232 ms on the GPU.
- The first image pays for the compilation: 6.7 s on the CPU and 10.4 s on
  the GPU at 512 px, with an empty compile cache. PyTorch keeps compiled code
  on disk, and in later processes the first image took 2.2 s and 2.4 s.
  Eager, it takes 0.1 s.
- The largest difference from the numpy images was 6.1e-16.
- These figures are under `compiled` in
  [`data/torch-benchmark.json`](data/torch-benchmark.json).

### Variation between runs

- PyTorch on the CPU varied between runs: 59 to 105 ms per image at 512 px,
  189 to 308 ms at 1024 px, and 1220 to 2133 ms per sweep.
- On the GPU the three runs agreed within 1%: 13.6 to 13.7 ms at 512 px,
  47.8 to 47.9 ms at 1024 px, and 452 to 455 ms per sweep.
