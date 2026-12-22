# Provenance

The optical model in [`src/simulator.py`](../src/simulator.py) is adapted from one
file of Terminal-Bench-Science:

| | |
|---|---|
| Repository | <https://github.com/harbor-framework/terminal-bench-science> |
| Revision | `d062d18d3fc276b10f02eaaff4a448d9728360f6` (15 December 2026) |
| File last changed | `44115c9f9c839f3d274ee400dc58cf3aa6c6981d` (PR #701) |
| Path | `tasks/physical-sciences/physics/inverse-lithography/environment/simulator.py` |
| SHA-256 | `917ccb67778e0ff5e278f32a112f31c0baffc3981db3e5832cc623f80cda39ed` |
| License | Apache-2.0, Copyright 2026 Harbor Framework Team |

`LICENSE` is the upstream license file at that revision. The upstream repository
has no `NOTICE` file. The benchmark canary comment is kept verbatim at the top
of `src/simulator.py`.

No other upstream file was used: no target pattern, hidden parameters,
calibration service, verifier or oracle solution. The example masks and test
masks here are synthetic and were written independently.

## Changes to the adapted code

Unchanged: the configuration and its validation, source sampling, frequency
grid, vector pupil, defocus phase, TCC contractions, mode ordering and
truncation, normalization, and shift conventions.

Changed:

- `np.linalg.eigh` on the whole TCC is replaced with `scipy.linalg.eigh`,
  which computes only the retained modes and one more for the gap check.
- `numpy.fft` is replaced with `scipy.fft`, with explicit axes and `workers`.
- Phase timers surround the existing operations.
- The mode cache is still an `lru_cache` of 8 entries. It now stores read-only
  arrays, and copies the retained modes so that the full eigenvector matrix can
  be freed.
- Complex and non-numeric masks are rejected instead of being converted, and
  masks are converted to C order.
- A warning is issued if mode truncation splits a degenerate eigenvalue cluster,
  and a nonpositive open-field intensity is an error.

## Reference data

On the `jax-xp` branch the optical formulas are shared between NumPy, JAX, and PyTorch.
The pupil uses functional array expressions, TCC contractions use matrix
products, and propagation pads modes instead of assigning array slices.
Sampling, normalization, and physical conventions are unchanged. A small
eigensolver wrapper delegates to SciPy for NumPy and to `jax.scipy.linalg.eigh`
for JAX or `torch.linalg.eigh` for PyTorch; FFTs use SciPy's native backend dispatch.
See [the implementation and accuracy checks](jax-xp.md). The reference data
below have not been regenerated for this refactoring.

### Frozen local implementation

[`tests/reference_impl/`](../tests/reference_impl/README.md) contains exact
copies of this repository's `src/simulator.py` and `src/lithography.py` at
revision `2ddc8b917e45e4fdb0a8abc19bfe7f3ba44b06f3`, the `main` revision before
the shared-backend refactor. These are the original local NumPy/SciPy
implementation and CLI, including the adaptations listed above, rather than
the unmodified Terminal-Bench-Science file.

The live comparison tests use that independent implementation for expected
images, with `rtol=1e-14`, `atol=1e-15`. The frozen model is itself checked
against the stored upstream images. Keep backend changes in `src/`; any
intentional reference update must record its source and reason in the
reference directory's README.

### Stored upstream images

`tests/reference.npz` holds images computed by the unmodified upstream file. To
regenerate it, or to also compare directly at 256 and 1024 pixels:

```sh
uv run --no-project --with numpy==2.5.4 python tests/generate_reference.py simulator.py
UPSTREAM_SIMULATOR=simulator.py uv run --no-project --with numpy==2.5.4 \
  --with scipy==1.18.1 --with pytest python -m pytest tests
```
