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
  variants install without the CUDA plugin and JAX runs on the CPU. Nothing
  warns. This is the cause of
  [astral-sh/uv#23931](https://github.com/astral-sh/uv/issues/23931) and of
  finding 7 in [uv-feedback.md](uv-feedback.md).
- **Compute works.** The JAX propagation agrees with SciPy to 3e-16 on the CPU,
  with CUDA 12 and with CUDA 13. Per image at 1024 px, JAX is 3.1 times faster
  than SciPy on the CPU, using about 18 cores against one, and 15.6 times
  faster on an RTX 2060. With the modes also built by JAX, a 16-value focus
  sweep at 512 px is 3.6 times faster on the CPU and 7.3 times on the GPU.
  The machine is shared with other users' jobs, so the timings are indicative
  only.

Measured on 22 December 2026: Linux x86-64, 64 logical CPUs, two GeForce RTX
2060 (6 GiB, SM 7.5), NVIDIA driver 615.71.10 (CUDA 13.4), CPython 3.13.18,
uv 0.14.0, JAX 0.12.2, NumPy 2.5.4, SciPy 1.18.1.

## 1. Packaging

### What was built

Today a user chooses the JAX accelerator with an extra: `jax` for the CPU,
`jax[cuda12]` or `jax[cuda13]` for an NVIDIA GPU. The extra adds
`jax-cuda12-plugin[with-cuda]` or `jax-cuda13-plugin[with-cuda]`, which bring
in the NVIDIA runtime wheels.

[`variants/jax/repack.py`](../variants/jax/repack.py) repacks the pure-Python
`jax` wheel from PyPI as three wheel variants. `jaxlib`, the plugins and the
NVIDIA wheels are not touched.

| Variant | Properties | Should install |
|---|---|---|
| `null` | none | what `jax` installs |
| `cu12` | `nvidia :: cuda_version_lower_bound :: 12.0`, `nvidia :: sm_arch :: 75_real` | what `jax[cuda12]` installs |
| `cu13` | `nvidia :: cuda_version_lower_bound :: 13.0`, `nvidia :: sm_arch :: 75_real` or `80_real` | what `jax[cuda13]` installs |

The three wheels have the same METADATA. The requirements of the two extras
are moved to the variants, and this is the whole change:

```diff
-Provides-Extra: cuda12
-Requires-Dist: jaxlib<=0.12.2,>=0.12.2; extra == "cuda12"
-Requires-Dist: jax-cuda12-plugin[with-cuda]<=0.12.2,>=0.12.2; extra == "cuda12"
+Requires-Dist: jaxlib<=0.12.2,>=0.12.2; variant_label == "cu12"
+Requires-Dist: jax-cuda12-plugin[with-cuda]<=0.12.2,>=0.12.2; variant_label == "cu12"
```

and the same for `cuda13` and `cu13`. The extras `cuda`, `cuda12`, `cuda13`,
`cuda12-local` and `cuda13-local` are removed, so `jax[cuda12]` is not
supported with these wheels; uv warns that the extra does not exist and
installs the CPU packages. The other extras (TPU, ROCm, oneAPI) are unchanged.

The script checks the download against the hash on PyPI, refuses any marker it
does not expect, and audits the result: every file other than METADATA, RECORD
and the new `variant.json` is identical to upstream, RECORD is correct, and the
requirements of each variant equal those of the matching upstream extra.

The sm_arch values are only the ones tested or adjacent here. As written,
`cu12` matches SM 7.5 only, and `cu13` does not match SM 9.0 or newer.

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
| `jax-0.12.2-py3-none-any-null.whl` | `38f5454c8f16288f96dc8127dbe9229375d4c0f50e8ac5b819c290b92a00d862` |
| `jax-0.12.2-py3-none-any-cu12.whl` | `80c1f7c3130cf4c631a452a2309d6f31967155a58a76a3b1b297beb09e84ae72` |
| `jax-0.12.2-py3-none-any-cu13.whl` | `aacb3639c72ad09c0e0b99d2db9d052f001439c6c5c593ea54d4325021e8b19f` |

### Result

[`variants/jax.toml`](../variants/jax.toml) makes uv take `jax` from the local
index and everything else from PyPI. `--variants-target` names a target file
in [`variants/jax/targets/`](../variants/jax/targets), so that one host can
resolve for all three kinds of machine.

```sh
uv venv --no-config --python 3.13 .venv-probe
uv pip install --config-file variants/jax.toml --python .venv-probe/bin/python \
  --only-binary :all: --variants-target variants/jax/targets/cuda12.toml \
  jax==0.12.2 numpy==2.5.4 scipy==1.18.1
```

| Target | Wheel selected | Packages installed | Ordinary control | Result |
|---|---|---|---|---|
| `cpu.toml` | `null` | 6 | `jax`: 6 | passed, same packages |
| `cuda12.toml` | `cu12` | 6 | `jax[cuda12]`: 21 | **failed**, 15 missing |
| `cuda13.toml` | `cu13` | 6 | `jax[cuda13]`: 23 | **failed**, 17 missing |
| none (this host detected) | `cu13` | 6 | `jax[cuda13]`: 23 | **failed**, 17 missing |

Selection is right in every row. On this host both CUDA variants are
compatible and uv prefers `cu13`. The missing packages are the plugin, its
PJRT wheel and the NVIDIA runtime wheels: the `variant_label` requirements are
never applied.

The script then runs on the CPU, with a CUDA-labelled wheel installed:

```console
$ uv run --config-file variants/jax.toml --python 3.13 src/lithography_jax.py --self-test
jax 0.12.2 (variant ['cu13']), jaxlib 0.12.2, CUDA plugin: none
JAX devices: cpu:0; x64 on
Using cpu:0 (no CUDA device: Unknown backend cuda. Available backends are ['cpu'])
```

Not tested: `uv lock`, hosts other than this one, a host whose driver supports
CUDA 12 only (resolved with a target file, not run), and pip.

### Smallest reproducer

[`variants/jax/sentinel.py`](../variants/jax/sentinel.py) builds a local index
of three empty projects, which shows the same thing without downloading JAX or
CUDA. `lithography-variant-probe` has `null`, `cu12` and `cu13` variants, all
declaring:

```text
Requires-Dist: lithography-cu12-sentinel==1 ; variant_label == "cu12"
Requires-Dist: lithography-cu13-sentinel==1 ; variant_label == "cu13"
```

```console
$ uv venv --no-config --python 3.13 .venv-probe
$ uv pip install --no-config --python .venv-probe/bin/python --preview-features wheel-variants \
    --default-index "$PWD/variants/work/jax/sentinel/index" \
    --variants-target variants/jax/targets/cuda12.toml lithography-variant-probe
 + lithography-variant-probe==1
```

| Target | Variant installed | Sentinel installed | Expected |
|---|---|---|---|
| `cpu.toml` | `null` | none | none |
| `cuda12.toml` | `cu12` | none | `lithography-cu12-sentinel` |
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

- [`src/simulator_jax.py`](../src/simulator_jax.py) is the propagation step
  written with JAX: filter the mask with each coherent mode and add up the
  intensities. It uses float64 and complex128, and with `jit` it is one
  compiled function with a `lax.scan` over the modes.
- [`src/lithography_jax.py`](../src/lithography_jax.py) is a second script,
  with `jax==0.12.2` added to the pins of `lithography.py`.
  [`lithography.py`](../src/lithography.py) is unchanged and does not import
  JAX.
- By default the coherent modes are still built on the CPU by NumPy's BLAS and
  SciPy's partial eigensolve. `build_modes()` in `simulator_jax.py` builds
  them with JAX instead (`setup="jax"`): the TCC in one matrix product over
  all source points, and `jax.numpy.linalg.eigh`, which computes every
  eigenvector where SciPy is asked for the leading 25 only. The tables under
  Timings use SciPy's modes; the focus sweep below compares the two.

```sh
uv venv --no-config --python 3.13 .venv-jax-cpu
uv pip install --no-config --python .venv-jax-cpu/bin/python \
  jax==0.12.2 numpy==2.5.4 scipy==1.18.1          # or "jax[cuda12]==0.12.2", "jax[cuda13]==0.12.2"
.venv-jax-cpu/bin/python src/lithography_jax.py --self-test --device cpu
.venv-jax-cpu/bin/python src/lithography_jax.py --benchmark --device cpu
```

`--device` is `cpu`, `cuda` or `auto`. `cuda` fails if JAX has no CUDA device,
and `auto` falls back to the CPU and prints the reason. It chooses among what
is installed and has no effect on installation.

### Agreement with SciPy

Whole images are compared at the tolerance of the existing tests
(`rtol=1e-8`, `atol=1e-10`). The largest differences in the benchmark:

| Environment | Device | Largest absolute error | Relative L2 error |
|---|---|---|---|
| `jax` | CPU | 2.2e-16 | 2.0e-16 |
| `jax[cuda12]` | RTX 2060 | 2.2e-16 | 2.7e-16 |
| `jax[cuda13]` | RTX 2060 | 2.2e-16 | 2.7e-16 |

[`tests/test_simulator_jax.py`](../tests/test_simulator_jax.py) passes in all
three environments (51 tests; the CUDA cases are skipped without a GPU). It
covers odd and even grids, three focus values, zero and open masks, scaling,
translation, jit against eager, modes built with JAX, and that results are
float64 on the requested device.

### Timings

The recorded runs are in [`data/jax-benchmark.json`](data/jax-benchmark.json).

Milliseconds per image, median of 5 passes over four 0/1 masks imaged through
the same 24 modes, in float64. Building the modes is not included. For JAX the
inputs and the result stay on the device. Each figure is the median of three
runs.

| Backend | 512 px | Speedup over SciPy | 1024 px | Speedup over SciPy |
|---|---|---|---|---|
| SciPy, 1 FFT worker | 133 | 1.0× | 613 | 1.0× |
| JAX CPU, all 64 CPUs | 37 | 3.6× | 198 | 3.1× |
| JAX CUDA 12, RTX 2060 | 12 | 11.3× | 39 | 15.6× |
| JAX CUDA 13, RTX 2060 | 12 | 10.9× | 39 | 15.7× |

CUDA 12 and CUDA 13 run at the same speed. Copying each mask to the GPU and
each image back adds 2 ms per image at 512 px and 5 ms at 1024 px.

The first image also pays for copying the modes and for compilation:

| First image, ms | JAX CPU | JAX CUDA 12 | JAX CUDA 13 |
|---|---|---|---|
| 512 px | 142 | 195 | 188 |
| 1024 px | 268 | 162 | 171 |

Building the modes on the CPU took about 110 ms at 512 px and 480 ms at
1024 px in these runs, and 2.5 to 8.9 s at 1024 px in an earlier pass while
the machine was busy.

### Focus sweep

A focus sweep builds new modes for every focus value, so it is the case where
building them with JAX matters. 16 focus values at 512 px, one mask,
milliseconds per sweep, median of 5 sweeps after the first:

| Modes built by | Propagation by | Device | Sweep | Of which modes | Speedup |
|---|---|---|---|---|---|
| SciPy | SciPy, 1 FFT worker | CPU | 3300 | 1500 | 1.0× |
| SciPy | JAX | CPU | 2550 | 1850 | 1.3× |
| SciPy | JAX | RTX 2060 | 2550 | 2300 | 1.3× |
| JAX | JAX | CPU | 905 | 311 | 3.6× |
| JAX | JAX | RTX 2060 | 452 | 235 | 7.3× |

```sh
.venv-jax-cpu/bin/python src/lithography_jax.py --focus-sweep --device cpu
```

- Each figure is the middle of two runs per environment, which agreed within
  3%. CUDA 12 and CUDA 13 gave the same times, and the SciPy row was the same
  in all three environments.
- The images agree with the all-SciPy sweep to 7e-16.
- The first JAX sweep also compiles: 1175 ms on the CPU and about 900 ms on
  the GPU.
- With SciPy's modes the sweep is limited by building them, so moving only the
  propagation to the GPU gains 1.3 times. SciPy's mode building was also
  slower in a process that runs JAX (1850 to 2300 ms against 1500 ms). The
  cause was not investigated.
- These environments use the NumPy and SciPy wheels from PyPI, which load two
  copies of OpenBLAS. The [benchmark report](variant-benchmark.md) measures a
  1.8 times faster sweep with the shared-OpenBLAS variant wheels; that
  combination was not timed against JAX.
- Not timed: a sweep at 1024 px.

### How many cores each backend used

The JAX CPU row above is many cores against SciPy's one. A separate run
measured CPU time divided by wall time over the warm propagation, which is the
average number of busy cores:

| Run | 512 px, ms | Busy cores | 1024 px, ms | Busy cores |
|---|---|---|---|---|
| JAX CPU, all 64 CPUs | 37 | 15.2 | 199 | 17.6 |
| SciPy, 1 FFT worker | 179 | 1.0 | 803 | 1.0 |
| SciPy, 4 FFT workers | 163 | 1.4 | 683 | 1.4 |
| SciPy, 16 FFT workers | 155 | 2.2 | 628 | 1.8 |
| JAX CPU, pinned to one CPU | 49 | 1.0 | 374 | 1.0 |
| SciPy, 1 FFT worker, pinned to one CPU | 178 | 1.0 | 786 | 1.0 |

- On one core (`taskset -c 8`) JAX is 3.6 times faster than SciPy at 512 px and
  2.1 times at 1024 px.
- SciPy gains little from FFT workers, 1.3 times at 1024 px with 16, because
  only its FFTs are threaded.
- SciPy is slower in this table than in the first one (179 and 803 ms against
  133 and 613 ms). Here JAX had already run in the same process; the cause
  was not investigated. Compare rows within one table.
- This was measured with a one-off script that is not in the repository.

### How reliable the timings are

The machine and both GPUs are shared with other users' jobs.

- The per-image figures come from three runs of each environment, taken in
  turn. Across the three, JAX took 11.8 to 13.1 ms at 512 px and 39.0 to
  39.5 ms at 1024 px on the GPU, and 36.8 to 37.0 ms and 197 to 201 ms on the
  CPU. SciPy took 131 to 135 ms and 609 to 627 ms.
- An earlier pass, while another job had the same GPU at 98% utilisation, gave
  77 to 87 ms at 1024 px. Those runs are not in the data file.
- The first-image times varied by up to 50 ms between runs.
- The focus sweep was run twice per environment, without recording GPU load.

## Not done

- The full benchmark matrix, install sizes and cache behaviour, and changes to
  the walkthrough site.
- Preserving the explicit `jax[cuda12]` extras next to the variants.
- Building the modes with JAX from the main command line: it is in
  `simulator_jax.py` and `--focus-sweep`, but not an option of the other
  actions.
- Inverse design with `jax.grad`.
