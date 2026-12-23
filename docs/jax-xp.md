# Shared NumPy, JAX, and PyTorch kernels

The `jax-xp` branch uses one optical implementation in `src/simulator.py`:

- `_vector_pupil` uses functional `where` and `stack` expressions with an `xp`
  namespace (`numpy`, `jax.numpy`, or `array_api_compat.torch`).
- `_tcc` uses the same matrix contractions and `source_batch_size` on all
  backends. Full batches use a Python loop or `jax.lax.scan`; a final short
  batch is computed separately, without padding or extra source samples.
- `_leading_eigenpairs` requests the leading `mode_count + 1` eigenpairs
  through a small `_eigh` wrapper: SciPy for NumPy, `jax.scipy.linalg.eigh`
  for JAX, and `xp.linalg.eigh` for PyTorch. The device backends solve the full
  spectrum and then slice.
- `_propagate` pads one coherent mode at a time using `xp.concat` and calls `scipy.fft.fft2`,
  `ifftshift`, and `ifft2`. Its accumulation body is shared by the Python loop
  and JAX scan. It never allocates a full image stack for all coherent modes.

There is one simulator module and one CLI; the separate JAX and PyTorch modules have been
removed. `coherent_modes`, `propagate`, and `simulate_aerial_image` accept the
same `xp`, `device` (where applicable), and `jit` options. All backends use
one cache, validation path, mode builder, and normalization routine.
`array_backend` handles lazy import, float64 configuration, and device choice;
`_kernel` binds the namespace and optionally applies `jax.jit`/`lax.scan`.
`benchmarks.py` only measures and checks computations through the shared API.
Source sampling, validation, mode selection, warnings, and normalization remain
shared host operations. This is not a single end-to-end differentiable program:
the number of retained positive modes is selected on the host.

## Running and testing

SciPy 2.0 still lacks native JAX/PyTorch support in `scipy.linalg.eigh`. The local
`_eigh` wrapper delegates to `jax.scipy.linalg.eigh` or `xp.linalg.eigh` and
slices the full spectrum for JAX or PyTorch inputs. It only covers the standard, explicitly Hermitian TCC problem
used here; it does not reimplement SciPy's generalized eigenproblem or option
validation. NumPy keeps SciPy's partial eigensolve. FFTs continue to use SciPy's
existing backend dispatch.

No patched SciPy checkout is required. The regression test
`test_eigh_does_not_require_scipy_device_support` checks all device backends
with `scipy.linalg.eigh` disabled. The independently developed SciPy patch
can still be upstreamed; once native support is available, this wrapper can
be replaced with the SciPy call.

Install `array-api-compat` alongside NumPy and SciPy, plus the optional backends
you want to use. For example:

```sh
python -m pip install numpy scipy array-api-compat jax torch pytest
export SCIPY_ARRAY_API=1
python -m pytest tests
python src/lithography.py --backend jax --self-test --device cpu
python src/lithography.py --backend jax --compare-backends --device cpu --json
python src/lithography.py --backend jax --focus-sweep --device cpu --json
python src/lithography.py --backend torch --self-test --device cpu
python src/lithography.py --backend torch --compare-backends --device cpu --json
python src/lithography.py --backend torch --focus-sweep --device cpu --json
```

Or use uv to install JAX alongside the script's dependencies:

```sh
SCIPY_ARRAY_API=1 uv run --no-config --python 3.14 --with "jax==0.12.2" \
  src/lithography.py --backend jax --compare-backends --device cpu --json
```

`SCIPY_ARRAY_API=1` enables FFT backend dispatch on older releases where it is
opt-in, including SciPy 1.18.1. Set it before importing SciPy.

Select `--device cuda` with a CUDA-enabled PyTorch build or the matching JAX
CUDA plugin. `--device auto` selects CUDA when available and otherwise CPU.
`--no-jit` disables JAX compilation of both mode building and propagation.
PyTorch runs eagerly, as the original PyTorch implementation did; passing
`jit=True` to its Python API raises an error. The CLI reports JIT off for it.
The default `--backend numpy` does not import JAX or PyTorch. Using one optional
backend does not require the other to be installed.
All ordinary CLI features (mask files, focus lists, saved arrays, previews,
self-tests, and fixed `--benchmark` cases) work with every backend.
`--compare-backends` measures identical prepared modes, while `--focus-sweep`
also compares independently built modes. Use `--backend jax` or `--backend torch` with either
comparison action; the default NumPy selection is also usable as a control.

The Python API uses the same functions:

```python
import simulator as sim

backend = "torch"  # or "numpy" / "jax"
xp, device = sim.array_backend(backend, "cpu")
jit = backend == "jax"
image = sim.simulate_aerial_image(mask, xp=xp, device=device, jit=jit)

# Keep arrays resident between repeated propagations:
values, modes = sim.coherent_modes(len(mask), xp=xp, device=device, jit=jit)
resident = sim.propagate(sim.asarray(mask, xp=xp, device=device),
                         values, modes, xp=xp, jit=jit)
sim.synchronize(resident)
host_image = sim.to_numpy(resident)
```

The high-level function returns a NumPy image; `propagate` returns a native
backend array. `sim.asarray` copies read-only NumPy storage before giving it
to mutable PyTorch tensors. `sim.to_numpy` handles CUDA-to-host transfers and
PyTorch conjugate views. `sim.synchronize` waits for JAX or CUDA results without
copying the output to the host, so resident timings include completed work.

## Accuracy and timing

`tests/reference_impl/` preserves the NumPy-only simulator and CLI from
pre-refactor `main` (`2ddc8b917e45e4fdb0a8abc19bfe7f3ba44b06f3`), without edits
to their source. `tests/test_reference_impl.py` compares each shared backend
directly against that frozen model, including JAX eager/JIT and PyTorch eager
execution on CPU and CUDA when available. Cases cover even/odd grids, positive/negative defocus, and
random, grating, and asymmetric masks. The reference is also checked against
the existing upstream `reference.npz` images, which remain unchanged.
See [the reference implementation](../tests/reference_impl/README.md) for how
to run the original CLI. New backend work belongs only in `src/`.

The benchmark checks every first-use, resident, and round-trip device result
against the NumPy result with `rtol=1e-14`, `atol=1e-15`. The absolute tolerance
handles roundoff near zero in normalized intensities. It rejects different
shapes, non-float64 results, non-finite values, or missing images. A failed
accuracy check aborts the comparison instead of reporting a speedup for a
different computation. JSON includes the tolerances, largest absolute error,
and relative L2 error, taking the worst errors across checked passes.

Propagation comparisons use exactly the same masks and precomputed coherent
modes. Transfers are verified with exact array equality outside the timed
sections. Focus sweeps additionally check images from independently built
NumPy, JAX, and PyTorch modes. Eigenvectors themselves are not compared
elementwise:
their phases and bases in degenerate eigenspaces are not unique.

Timers stop after synchronization or copying results to NumPy. The first
JAX pass includes compilation; subsequent passes reuse it. NumPy's optional
phase timers are not executed inside device kernels; those backends report
combined mode-building and propagation times instead. Only NumPy receives FFT
`workers`; JAX and PyTorch control their own parallelism. All backends use
float64/complex128, but NumPy's partial LAPACK eigensolve and the device
backends' full eigensolves followed by slicing remain different algorithms. Equal workloads and numerical equivalence
do not imply identical instruction counts or identical threading.

The timing tables in `jax-variants.md` and `pytorch.md` describe the earlier
implementations.
They are historical results, not measurements of this branch. Re-run the
benchmarks before making performance claims about the shared implementation.
