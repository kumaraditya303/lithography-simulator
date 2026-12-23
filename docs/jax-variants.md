# JAX wheel variants

This is the historical report for the separate JAX implementation. On `jax-xp`,
its modules and CLI have been merged into `simulator.py` and `lithography.py`.
Use [the current instructions](jax-xp.md) for this branch; the commands and
measurements below refer to the earlier revision.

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
- **Compute works.** The JAX propagation agrees with SciPy to 3e-16 on the CPU
  and with CUDA 13 on a GPU. Per image at 1024 px, JAX is 3.1 times faster
  than SciPy on the CPU and 15.5 times faster on an RTX 2060. With the modes
  also built by JAX, a 16-value focus sweep at 512 px is 3.5 times faster on
  the CPU and 7.0 times on the GPU. These are measured with the variant
  wheels, with the CUDA plugin named in the install command.

Measured on 22 December 2026: Linux x86-64, 64 logical CPUs, two GeForce RTX
2060 (6 GiB, SM 7.5), NVIDIA driver 615.71.10 (CUDA 13.4), CPython 3.13.18,
uv 0.14.0, JAX 0.12.2, NumPy 2.5.4, SciPy 1.18.1.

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

The script then runs on the CPU, with a CUDA-labelled wheel installed:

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
self-test and the 51 tests pass on the RTX 2060.

All timings in part 2 are from the variant wheels: this environment for the
GPU, and the `null` variant for the CPU. The ordinary `jax` and `jax[cuda13]`
installs from PyPI were timed alongside and gave the same per-image and sweep
figures within 2%,
as expected for wheels with the same Python files, so they are not reported
separately.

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

### What was added

- [`src/simulator_jax.py`](https://github.com/kumaraditya303/lithography-simulator/blob/2ddc8b9/src/simulator_jax.py) is the propagation step
  written with JAX: filter the mask with each coherent mode and add up the
  intensities. It uses float64 and complex128, and with `jit` it is one
  compiled function with a `lax.scan` over the modes.
- [`src/lithography_jax.py`](https://github.com/kumaraditya303/lithography-simulator/blob/2ddc8b9/src/lithography_jax.py) is a second script,
  with `jax==0.12.2` added to the pins of `lithography.py`.
  [`lithography.py`](../src/lithography.py) is unchanged and does not import
  JAX.
- By default the coherent modes are still built on the CPU by NumPy's BLAS and
  SciPy's partial eigensolve. `build_modes()` in `simulator_jax.py` builds
  them with JAX instead (`setup="jax"`): the TCC in one matrix product over
  all source points, and `jax.numpy.linalg.eigh`, which computes every
  eigenvector where SciPy is asked for the leading 25 only. The tables under
  Timings use SciPy's modes; the focus sweep below compares the two.

Without building the variant wheels, the ordinary installs run the same code:

```sh
uv run --no-config src/lithography_jax.py --benchmark --device cpu
uv run --no-config src/lithography_jax.py --self-test --device cpu
uv run --no-config --with "jax[cuda13]" src/lithography_jax.py --benchmark --device cuda
```

`--device` is `cpu`, `cuda` or `auto`. `cuda` fails if JAX has no CUDA device,
and `auto` falls back to the CPU and prints the reason. It chooses among what
is installed and has no effect on installation.

### Agreement with SciPy

Whole images are compared at the tolerance of the existing tests
(`rtol=1e-8`, `atol=1e-10`). The largest differences in the benchmark:

| Environment | Device | Largest absolute error | Relative L2 error |
|---|---|---|---|
| `null` variant | CPU | 2.2e-16 | 2.0e-16 |
| `cu13` variant | RTX 2060 | 2.2e-16 | 2.7e-16 |

[`tests/test_simulator_jax.py`](https://github.com/kumaraditya303/lithography-simulator/blob/2ddc8b9/tests/test_simulator_jax.py) passes in both
environments (51 tests; the CUDA cases are skipped without a GPU). It
covers odd and even grids, three focus values, zero and open masks, scaling,
translation, jit against eager, modes built with JAX, and that results are
float64 on the requested device.

### Timings

The medians are recorded in [`data/jax-benchmark.json`](data/jax-benchmark.json).

Milliseconds per image, median of 5 passes over four 0/1 masks imaged through
the same 24 modes, in float64. Building the modes is not included. For JAX the
inputs and the result stay on the device. Each figure is the median of three
runs.

| Backend | 512 px | Speedup over SciPy | 1024 px | Speedup over SciPy |
|---|---|---|---|---|
| SciPy, 1 FFT worker | 132 | 1.0× | 605 | 1.0× |
| JAX CPU, `null` variant, all 64 CPUs | 37 | 3.6× | 193 | 3.1× |
| JAX CUDA 13, `cu13` variant, RTX 2060 | 12 | 11.2× | 39 | 15.5× |

Copying each mask to the GPU and
each image back adds 2 ms per image at 512 px and 5 ms at 1024 px.

The first image also pays for copying the modes and for compilation:

| First image, ms | JAX CPU | JAX CUDA 13 |
|---|---|---|
| 512 px | 139 | 183 |
| 1024 px | 261 | 175 |

Building the modes on the CPU took about 110 ms at 512 px and 470 ms at
1024 px in these runs, and 2.5 to 8.9 s at 1024 px in an earlier pass while
the machine was busy.

### Focus sweep

A focus sweep builds new modes for every focus value, so it is the case where
building them with JAX matters. 16 focus values at 512 px, one mask,
milliseconds per sweep, median of 5 sweeps after the first:

| Modes built by | Propagation by | Device | Sweep | Of which modes | Speedup |
|---|---|---|---|---|---|
| SciPy | SciPy, 1 FFT worker | CPU | 3179 | 1424 | 1.0× |
| SciPy | JAX | CPU | 2560 | 1865 | 1.2× |
| SciPy | JAX | RTX 2060 | 2525 | 2270 | 1.3× |
| JAX | JAX | CPU | 905 | 309 | 3.5× |
| JAX | JAX | RTX 2060 | 454 | 233 | 7.0× |

```sh
.venv-jax-variant-cu13/bin/python src/lithography_jax.py --focus-sweep --device cuda
```

- Each figure is the middle of two runs per environment, which agreed within
  5%. The SciPy row is from the CPU environment; in the GPU environment it
  took 3127 ms.
- The images agree with the all-SciPy sweep to 6e-16.
- The first JAX sweep also compiles: 1179 ms on the CPU and about 890 ms on
  the GPU.
- With SciPy's modes the sweep is limited by building them, so moving only the
  propagation to the GPU gains 1.3 times. SciPy's mode building was also
  slower in a process that runs JAX (1830 to 2320 ms against 1370 to
  1470 ms).
- These environments use the NumPy and SciPy wheels from PyPI, which load two
  copies of OpenBLAS. The [benchmark report](variant-benchmark.md) measures a
  1.8 times faster sweep with the shared-OpenBLAS variant wheels; that
  combination was not timed against JAX.
- Not timed: a sweep at 1024 px.

### Variation between runs

- The per-image figures come from three runs of each environment, taken in
  turn. Across the three, JAX took 11.8 to 12.2 ms at 512 px and 39.1 ms at
  1024 px on the GPU, and 36.2 to 36.8 ms and 193 to 195 ms on the CPU. SciPy
  took 129 to 132 ms and 601 to 609 ms.
- The first-image times varied by up to 12 ms between runs.
- The focus sweep was run twice per environment.

## Not done

- The full benchmark matrix, install sizes and cache behaviour, and changes to
  the walkthrough site.
- A CUDA 12 variant, and preserving the explicit `jax[cuda13]` extra next to
  the variant.
- Building the modes with JAX from the main command line: it is in
  `simulator_jax.py` and `--focus-sweep`, but not an option of the other
  actions.
- Inverse design with `jax.grad`.
