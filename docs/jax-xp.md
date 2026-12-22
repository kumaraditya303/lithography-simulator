# Shared NumPy and JAX kernels

The `jax-xp` branch uses one optical implementation in `src/simulator.py`:

- `_vector_pupil` uses functional `where` and `stack` expressions with an `xp`
  namespace (`numpy` or `jax.numpy`).
- `_tcc` uses the same matrix contractions and `source_batch_size` on both
  backends. Full batches use a Python loop or `jax.lax.scan`; a final short
  batch is computed separately, without padding or extra source samples.
- `_leading_eigenpairs` requests the leading `mode_count + 1` eigenpairs
  through a small `_eigh` wrapper: SciPy for NumPy and `jax.scipy.linalg.eigh`
  followed by slicing for JAX.
- `_propagate` pads one coherent mode at a time and calls `scipy.fft.fft2`,
  `ifftshift`, and `ifft2`. Its accumulation body is shared by the Python loop
  and JAX scan. It never allocates a full image stack for all coherent modes.

There is one simulator module and one CLI; the separate JAX modules have been
removed. `coherent_modes`, `propagate`, and `simulate_aerial_image` accept the
same `xp`, `device` (where applicable), and `jit` options. Both backends use
one cache, validation path, mode builder, and normalization routine.
`array_backend` handles lazy import, float64 configuration, and device choice;
`_kernel` binds the namespace and optionally applies `jax.jit`/`lax.scan`.
`benchmarks.py` only measures and checks computations through the shared API.
Source sampling, validation, mode selection, warnings, and normalization remain
shared host operations. This is not a single end-to-end differentiable program:
the number of retained positive modes is selected on the host.

## Running and testing

SciPy 2.0 still lacks native JAX support in `scipy.linalg.eigh`. The local
`_eigh` wrapper delegates to `jax.scipy.linalg.eigh` and slices the full spectrum
for JAX inputs. It only covers the standard, explicitly Hermitian TCC problem
used here; it does not reimplement SciPy's generalized eigenproblem or option
validation. NumPy keeps SciPy's partial eigensolve. FFTs continue to use SciPy's
existing backend dispatch.

No patched SciPy checkout is required. The regression test
`test_eigh_does_not_require_scipy_jax_support` checks eager and JIT execution
with `scipy.linalg.eigh` disabled. The independently developed SciPy patch
can still be upstreamed; once native support is available, this wrapper can
be replaced with the SciPy call.

Use a Python environment containing NumPy, SciPy, JAX, and pytest. For example:

```sh
python -m pip install numpy scipy jax pytest
export SCIPY_ARRAY_API=1
python -m pytest tests
python src/lithography.py --backend jax --self-test --device cpu
python src/lithography.py --backend jax --compare-backends --device cpu --json
python src/lithography.py --backend jax --focus-sweep --device cpu --json
```

Or use uv to install JAX alongside the script's dependencies:

```sh
SCIPY_ARRAY_API=1 uv run --no-config --python 3.14 --with "jax==0.12.2" \
  src/lithography.py --backend jax --compare-backends --device cpu --json
```

`SCIPY_ARRAY_API=1` enables FFT backend dispatch on older releases where it is
opt-in, including SciPy 1.18.1. Set it before importing SciPy.

Select `--device cuda` in an environment with the matching JAX CUDA plugin.
`--no-jit` disables compilation of both the mode builder and propagation.
The default `--backend numpy` works without importing or installing JAX.
All ordinary CLI features (mask files, focus lists, saved arrays, previews,
self-tests, and fixed `--benchmark` cases) work with either backend.
`--compare-backends` measures identical prepared modes, while `--focus-sweep`
also compares independently built modes. Use `--backend jax` with either
comparison action; the default NumPy selection is also usable as a control.

The Python API uses the same functions:

```python
import simulator as sim

xp, device = sim.array_backend("jax", "cpu")  # or "numpy", "cpu"
image = sim.simulate_aerial_image(mask, xp=xp, device=device, jit=True)

# Keep arrays resident between repeated propagations:
values, modes = sim.coherent_modes(len(mask), xp=xp, device=device, jit=True)
resident = sim.propagate(xp.asarray(mask, device=device), values, modes, xp=xp, jit=True)
```

The high-level function returns a NumPy image; `propagate` returns a native
backend array. Call `block_until_ready()` on JAX results before timing them.

## Accuracy and timing

`tests/reference_impl/` preserves the NumPy-only simulator and CLI from
pre-refactor `main` (`2ddc8b917e45e4fdb0a8abc19bfe7f3ba44b06f3`), without edits
to their source. `tests/test_reference_impl.py` compares each shared backend
directly against that frozen model, including JAX eager/JIT execution and CUDA
when available. Cases cover even/odd grids, positive/negative defocus, and
random, grating, and asymmetric masks. The reference is also checked against
the existing upstream `reference.npz` images, which remain unchanged.
See [the reference implementation](../tests/reference_impl/README.md) for how
to run the original CLI. New backend work belongs only in `src/`.

The benchmark checks every first-use, resident, and round-trip JAX result
against the NumPy result with `rtol=1e-14`, `atol=1e-15`. The absolute tolerance
handles roundoff near zero in normalized intensities. It rejects different
shapes, non-float64 results, non-finite values, or missing images. A failed
accuracy check aborts the comparison instead of reporting a speedup for a
different computation. JSON includes the tolerances, largest absolute error,
and relative L2 error, taking the worst errors across checked passes.

Propagation comparisons use exactly the same masks and precomputed coherent
modes. Transfers are verified with exact array equality outside the timed
sections. Focus sweeps additionally check images from independently built
NumPy and JAX modes. Eigenvectors themselves are not compared elementwise:
their phases and bases in degenerate eigenspaces are not unique.

Timers stop after synchronization or copying results to NumPy. The first
pass includes compilation; subsequent passes reuse it. NumPy's optional phase
timers are not executed inside JAX kernels; JAX reports combined mode-building
and propagation times instead. Only NumPy receives FFT `workers`;
JAX controls its own parallelism. Both backends use float64/complex128, but
NumPy's partial LAPACK eigensolve and JAX's full eigensolve followed by slicing
remain different backend algorithms. Equal workloads and numerical equivalence
do not imply identical instruction counts or identical threading.

The timing tables in `jax-variants.md` describe the earlier implementations.
They are historical results, not measurements of this branch. Re-run the
benchmarks before making performance claims about the shared implementation.
