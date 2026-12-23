# JAX wheel variants

Two experiments, which do not depend on each other:

1. **Packaging.** Can plain `jax==0.12.2` install the CUDA plugin on a host
   with an NVIDIA GPU and nothing extra on a host without one, through wheel
   variants in uv?
2. **Compute.** With the same coherent modes and masks, how do SciPy, JAX on
   the CPU and JAX on a GPU compare?

Results:

- **Packaging is blocked in uv 0.14.0.** uv selects the right `jax` variant on
  every target, but it does not evaluate `variant_label` markers, so the CUDA
  variant installs without the CUDA plugin and JAX runs on the CPU. Nothing
  warns. This is the cause of
  [astral-sh/uv#23931](https://github.com/astral-sh/uv/issues/23931) and of
  finding 7 in [uv-feedback.md](uv-feedback.md).
- **Compute works.** The JAX images agree with numpy to 5.6e-16 on the CPU
  and with CUDA 13 on a GPU. Per image at 1024 px, JAX is 2.7 times faster
  than SciPy on the CPU and 13.6 times faster on an RTX 2060. With the modes
  also built by JAX, a 16-value focus sweep at 512 px is 3.4 times faster on
  the CPU and 7.2 times on the GPU. These are measured with the variant
  wheels, with the CUDA plugin named in the install command.

Linux x86-64 on an AMD Ryzen Threadripper 3970X (32 cores, 64 threads), two
GeForce RTX 2060 (6 GiB, SM 7.5), NVIDIA driver 615.71.10 (CUDA 13.4),
CPython 3.13.18, uv 0.14.0, JAX 0.12.2, NumPy 2.5.4, SciPy 1.18.1. The
packaging was tested on 22 December 2026, and the timings were measured on
23 December 2026.

## 1. Packaging

### What was built

Today a user chooses the JAX accelerator with an extra: `jax` for the CPU,
`jax[cuda13]` for an NVIDIA GPU with CUDA 13. The extra adds
`jax-cuda13-plugin[with-cuda]`, which brings in the NVIDIA runtime wheels.

[`variants/jax/repack.py`](../variants/jax/repack.py) repacks the pure-Python
`jax` wheel from PyPI as two wheel variants. `jaxlib`, the plugin and the
NVIDIA wheels are not touched.

| Variant | Properties | Should install |
|---|---|---|
| `null` | none | what `jax` installs |
| `cu13` | `nvidia :: cuda_version_lower_bound :: 13.0`, `nvidia :: sm_arch :: 75_real` or `80_real` | what `jax[cuda13]` installs |

The two wheels have the same METADATA. The requirements of the extra are moved
to the variant, and this is the whole change:

```diff
-Provides-Extra: cuda13
-Requires-Dist: jaxlib<=0.12.2,>=0.12.2; extra == "cuda13"
-Requires-Dist: jax-cuda13-plugin[with-cuda]<=0.12.2,>=0.12.2; extra == "cuda13"
+Requires-Dist: jaxlib<=0.12.2,>=0.12.2; variant_label == "cu13"
+Requires-Dist: jax-cuda13-plugin[with-cuda]<=0.12.2,>=0.12.2; variant_label == "cu13"
```

The extras `cuda`, `cuda12`, `cuda13`, `cuda12-local` and `cuda13-local` are
removed, so `jax[cuda13]` is not supported with these wheels; uv warns that
the extra does not exist and installs the CPU packages. The other extras (TPU,
ROCm, oneAPI) are unchanged.

There is no CUDA 12 variant. A host whose driver supports CUDA 12 only gets the
`null` variant and runs on the CPU.

The script checks the download against the hash on PyPI, refuses any marker it
does not expect, and audits the result: every file other than METADATA, RECORD
and the new `variant.json` is identical to upstream, RECORD is correct, and the
requirements of the `cu13` variant equal those of the upstream `cuda13` extra.

The sm_arch values are only the ones tested or adjacent here. As written,
`cu13` does not match SM 9.0 or newer.

These are local experimental wheels, not JAX releases, and are not published.

### Building them

```sh
uv venv --no-config --python 3.13 variants/work/jax/.venv-repack
uv pip install --no-config --python variants/work/jax/.venv-repack/bin/python wheel packaging \
  "variantlib[cli] @ git+https://github.com/wheelnext/variantlib.git@053d0b45198fe06990282d574dc846578b6e7f10" \
  "nvidia-variant-provider @ git+https://github.com/wheelnext/nvidia-variant-provider.git@ffea5d3bf372d7a3b4504b4ee295282417af767c"
variants/work/jax/.venv-repack/bin/python variants/jax/repack.py     # the jax variants
variants/work/jax/.venv-repack/bin/python variants/jax/sentinel.py   # the probe below
```

`repack.py` writes the wheels, a local index and `manifest.json` under
`variants/work/jax/`, which git ignores. A rebuild with the same tool versions
gives the same files:

| File | SHA-256 |
|---|---|
| `jax-0.12.2-py3-none-any.whl` (PyPI) | `5c9eb73a69fc0a5df30f81fa9f1b53e8299148a2fb47ccb22447554097951d1f` |
| `jax-0.12.2-py3-none-any-null.whl` | `97fb81bdd5d3cac5ae36c892cfeb233daf44e4b3bd1930e82d6ce64dac226f2c` |
| `jax-0.12.2-py3-none-any-cu13.whl` | `289b8af87ccd3fd575fc5b03bbd0d49ab9ecdca37fb010f078fd4dab525e11f3` |

### Result

[`variants/jax.toml`](../variants/jax.toml) makes uv take `jax` from the local
index and everything else from PyPI. `--variants-target` names a target file
in [`variants/jax/targets/`](../variants/jax/targets), so that one host can
resolve for both kinds of machine.

```sh
uv venv --no-config --python 3.13 .venv-probe
uv pip install --config-file variants/jax.toml --python .venv-probe/bin/python \
  --only-binary :all: --variants-target variants/jax/targets/cuda13.toml \
  jax numpy scipy
```

| Target | Wheel selected | Packages installed | Ordinary control | Result |
|---|---|---|---|---|
| `cpu.toml` | `null` | 6 | `jax`: 6 | passed, same packages |
| `cuda13.toml` | `cu13` | 6 | `jax[cuda13]`: 23 | **failed**, 17 of the 23 not installed |
| none (this host detected) | `cu13` | 6 | `jax[cuda13]`: 23 | **failed**, 17 of the 23 not installed |

Selection is right in every row. A target whose driver supports CUDA 12 only
gets `null`, as intended. The 17 packages that are not installed are
`jax-cuda13-plugin`, `jax-cuda13-pjrt` and 15 NVIDIA runtime wheels: the
`variant_label` requirements are never applied.

The script then runs on the CPU, with a CUDA-labelled wheel installed. This is
the output of the earlier JAX script,
[`src/lithography_jax.py`](https://github.com/kumaraditya303/lithography-simulator/blob/3971ccf/src/lithography_jax.py):

```console
$ uv run --config-file variants/jax.toml --python 3.13 src/lithography_jax.py --self-test
jax 0.12.2 (variant ['cu13']), jaxlib 0.12.2, CUDA plugin: none
JAX devices: cpu:0; x64 on
Using cpu:0 (no CUDA device: Unknown backend cuda. Available backends are ['cpu'])
```

### The cu13 wheel on the GPU

The wheel itself works on the GPU once its dependencies are there. Until uv
evaluates the marker, the plugin has to be named in the command:

```sh
uv venv --no-config --python 3.13
uv pip install --config-file variants/jax.toml --only-binary :all: \
    --variants-target variants/jax/targets/cuda13.toml \
    jax "jax-cuda13-plugin[with-cuda]" numpy scipy
.venv/bin/python src/lithography_jax.py --self-test --device cuda
```

```text
jax 0.12.2 (variant ['cu13']), jaxlib 0.12.2, CUDA plugin: jax-cuda13-plugin 0.12.2
Using cuda:0 (requested)
```

This installs the `cu13` wheel and the same 23 packages as `jax[cuda13]`. The
self-test of the earlier script and its 51 tests passed on the RTX 2060.

The GPU timings in part 2 come from this environment with `array-api-compat`
added, and the current script:

```sh
uv pip install --config-file variants/jax.toml --only-binary :all: \
    --variants-target variants/jax/targets/cuda13.toml \
    jax "jax-cuda13-plugin[with-cuda]" numpy scipy array-api-compat
SCIPY_ARRAY_API=1 .venv/bin/python src/lithography.py --backend jax --compare-backends --device cuda
```

All timings in part 2 are from the variant wheels: this environment for the
GPU, and the `null` variant for the CPU. The ordinary `jax` and `jax[cuda13]`
installs from PyPI install the same versions of jaxlib and the CUDA plugin,
and were not timed again for these results.

Not tested: `uv lock`, hosts other than this one, and pip.

### Smallest reproducer

[`variants/jax/sentinel.py`](../variants/jax/sentinel.py) builds a local index
of two empty projects, which shows the same thing without downloading JAX or
CUDA. `lithography-variant-probe` has `null` and `cu13` variants, both
declaring:

```text
Requires-Dist: lithography-cu13-sentinel==1 ; variant_label == "cu13"
```

```console
$ uv venv --no-config --python 3.13 .venv-probe
$ uv pip install --no-config --python .venv-probe/bin/python --preview-features wheel-variants \
    --default-index "$PWD/variants/work/jax/sentinel/index" \
    --variants-target variants/jax/targets/cuda13.toml lithography-variant-probe
 + lithography-variant-probe==1
```

| Target | Variant installed | Sentinel installed | Expected |
|---|---|---|---|
| `cpu.toml` | `null` | none | none |
| `cuda13.toml` | `cu13` | none | `lithography-cu13-sentinel` |
| none (this host detected) | `cu13` | none | `lithography-cu13-sentinel` |

[uv#23374](https://github.com/astral-sh/uv/pull/23374) describes this state:
the markers are parsed, and `variant_label` is the empty string for every
wheel. Evaluation was proposed in
[uv#23221](https://github.com/astral-sh/uv/pull/23221), which was closed
without being merged.

Two more observations:

- `packaging` 26.4 rejects `variant_label` in a requirement
  (`Expected a marker variable or quoted string`), so tools which parse
  metadata with it cannot read these wheels.
- uv logs ``Unknown variant metadata schema
  `https://variants-schema.wheelnext.dev/v0.2.0.json` `` for the files that
  variantlib writes, and carries on.

## 2. Compute

### What is compared

[`src/simulator.py`](../src/simulator.py) has one implementation of the
simulation for numpy, JAX and PyTorch, described in
[array-backends.md](array-backends.md). With `--backend jax` it runs with JAX
arrays, in float64 and complex128. With `jit`, the propagation is one
compiled function with a `lax.scan` over the modes.

- `--compare-backends` times the propagation only. SciPy and JAX filter the
  same masks through the same 24 coherent modes, built by numpy's BLAS and
  SciPy's partial eigensolve.
- `--focus-sweep` builds new modes for every focus value, with SciPy or with
  JAX. JAX builds the TCC with matrix products over the source points, 128 at
  a time, and `jax.scipy.linalg.eigh` computes every eigenvector, where SciPy
  is asked for the leading 25 only.

Without building the variant wheels, the ordinary installs run the same code:

```sh
SCIPY_ARRAY_API=1 uv run --no-config --with jax \
    src/lithography.py --backend jax --compare-backends --device cpu
SCIPY_ARRAY_API=1 uv run --no-config --with "jax[cuda13]" \
    src/lithography.py --backend jax --compare-backends --device cuda
```

`--device` is `cpu`, `cuda` or `auto`. `cuda` fails if JAX has no CUDA device,
and `auto` falls back to the CPU. It chooses among what is installed and has
no effect on installation.

### Agreement with numpy

Every timed image is checked against the numpy image with `rtol=1e-14` and
`atol=1e-15` before a time is reported. The largest absolute difference in
these runs, on the CPU and the GPU together, was 5.6e-16.

[`tests/test_simulator_backends.py`](../tests/test_simulator_backends.py) and
[`tests/test_reference_impl.py`](../tests/test_reference_impl.py) run JAX with
and without `jit`, on the CPU and on CUDA when there is a GPU. They cover odd
and even grids, several focus values, zero and open masks, scaling,
translation, modes built with JAX, and that results are float64 on the
requested device.

### Timings

The medians are recorded in [`data/jax-benchmark.json`](data/jax-benchmark.json).

Milliseconds per image, median of 5 passes over four 0/1 masks imaged through
the same 24 modes, in float64. Building the modes is not included. For JAX the
inputs and the result stay on the device. Each figure is the median of three
runs.

| Backend | 512 px | Speedup over SciPy | 1024 px | Speedup over SciPy |
|---|---|---|---|---|
| SciPy, 1 FFT worker | 112 | 1.0× | 533 | 1.0× |
| JAX CPU, `null` variant, all 64 CPUs | 43.5 | 2.6× | 199 | 2.7× |
| JAX CUDA 13, `cu13` variant, RTX 2060 | 11.8 | 9.5× | 39.2 | 13.6× |

The SciPy row is from the CPU environment. In the GPU environment SciPy took
116 ms and 537 ms.

Copying each mask to the GPU and each image back adds 1.6 ms per image at
512 px and 6.6 ms at 1024 px.

The first image also pays for copying the modes and for compilation:

| First image, ms | JAX CPU | JAX CUDA 13 |
|---|---|---|
| 512 px | 192 | 280 |
| 1024 px | 319 | 227 |

### Focus sweep

A focus sweep builds new modes for every focus value, so it is the case where
building them with JAX matters. 16 focus values at 512 px, one mask,
milliseconds per sweep, median of 5 sweeps after the first:

| Modes built by | Propagation by | Device | Sweep | Of which modes | Speedup |
|---|---|---|---|---|---|
| SciPy | SciPy, 1 FFT worker | CPU | 3293 | 1365 | 1.0× |
| SciPy | JAX | CPU | 2560 | 1806 | 1.3× |
| SciPy | JAX | RTX 2060 | 2478 | 2230 | 1.3× |
| JAX | JAX | CPU | 977 | 333 | 3.4× |
| JAX | JAX | RTX 2060 | 459 | 259 | 7.2× |

```sh
SCIPY_ARRAY_API=1 .venv/bin/python src/lithography.py --backend jax --focus-sweep --device cuda
```

- Each figure is the median of three runs per environment. The SciPy row is
  from the GPU environment; in the CPU environment it took 4120 ms.
- The first JAX sweep also compiles: 1383 ms on the CPU and 1020 ms on the
  GPU.
- With SciPy's modes the sweep is limited by building them, so moving only the
  propagation to the GPU gains 1.3 times. SciPy's mode building was also
  slower when JAX did the propagation: 1806 and 2230 ms, against 1418 and
  1365 ms with SciPy alone.
- These environments use the NumPy and SciPy wheels from PyPI, which load two
  copies of OpenBLAS. The [benchmark report](variant-benchmark.md) measures a
  1.8 times faster sweep with the shared-OpenBLAS variant wheels; that
  combination was not timed against JAX.
- Not timed: a sweep at 1024 px.

### Variation between runs

- Across the three per-image runs, JAX took 11.7 to 14.0 ms at 512 px and
  39.2 to 39.6 ms at 1024 px on the GPU, and 43.1 to 43.6 ms and 196 to
  199 ms on the CPU.
- Single JAX sweeps took 450 to 464 ms on the GPU and 966 to 1000 ms on the
  CPU. Single SciPy sweeps took 3148 to 3532 ms in the GPU environment and
  3610 to 4295 ms in the CPU environment.

## Not done

- The full benchmark matrix, and install sizes and cache behaviour.
- A CUDA 12 variant, and preserving the explicit `jax[cuda13]` extra next to
  the variant.
- Inverse design with `jax.grad`.
