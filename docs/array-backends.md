# numpy, JAX and PyTorch

The simulator in [`src/simulator.py`](../src/simulator.py) has one
implementation of the optics for numpy, JAX and PyTorch. It is written against
an array namespace `xp`: `numpy`, `jax.numpy` or `array_api_compat.torch`.
[`src/lithography.py`](../src/lithography.py) selects one with
`--backend numpy|jax|torch`, and numpy is the default.

## Running it

JAX and PyTorch are optional. The numpy backend does not import them, and each
of the two works without the other installed. `array-api-compat` is a
dependency of the script.

```sh
# numpy and scipy only
uv run --no-config --python 3.13 src/lithography.py --self-test

# JAX on the CPU, or on an NVIDIA GPU with a CUDA 13 driver
SCIPY_ARRAY_API=1 uv run --no-config --python 3.13 --with jax \
    src/lithography.py --backend jax --compare-backends --device cpu
SCIPY_ARRAY_API=1 uv run --no-config --python 3.13 --with "jax[cuda13]" \
    src/lithography.py --backend jax --compare-backends --device cuda

# PyTorch on the CPU, or on an NVIDIA GPU with a CUDA 13.4 driver
SCIPY_ARRAY_API=1 uv run --no-config --python 3.13 --with torch \
    --index https://download.pytorch.org/whl/cpu \
    src/lithography.py --backend torch --compare-backends --device cpu
SCIPY_ARRAY_API=1 uv run --no-config --python 3.13 --with torch \
    --index https://download.pytorch.org/whl/cu134 \
    src/lithography.py --backend torch --compare-backends --device cuda
```

`SCIPY_ARRAY_API=1` lets scipy 1.18 take JAX arrays and PyTorch tensors in
`scipy.fft`. It has to be set before scipy is imported.

- `--compare-backends` times one image with numpy and with the selected
  backend, through the same coherent modes. `--sizes` sets the grids.
- `--focus-sweep` times a 16-value focus sweep, with the modes built by scipy
  and by the selected backend.
- `--self-test` checks the backend's images against numpy.
- `--json` prints the comparison results as JSON.
- `--device` is `cpu`, `cuda` or `auto`. `cuda` fails if the backend has no
  CUDA device, and `auto` uses the GPU if there is one and otherwise the CPU.
- `--jit` and `--no-jit` turn compilation on and off, with `jax.jit` for JAX
  and `torch.compile` for PyTorch. It is on by default for JAX and off for
  PyTorch.

The other options, such as `--mask`, `--focus-nm`, `--output-dir` and
`--benchmark`, work with every backend.

From Python:

```python
import simulator as sim

mask = sim.make_mask("contacts", 512, pixel_size_nm=1.0, pitch_nm=128.0, width_nm=64.0)
xp, device = sim.array_backend("jax", "cpu")
image = sim.simulate_aerial_image(mask, xp=xp, device=device, jit=True)

# Keep the arrays on the device between images
values, modes = sim.coherent_modes(len(mask), xp=xp, device=device, jit=True)
image = sim.propagate(sim.asarray(mask, xp=xp, device=device), values, modes, xp=xp, jit=True)
sim.synchronize(image)
host_image = sim.to_numpy(image)
```

`simulate_aerial_image` returns a numpy array, and `propagate` returns an
array of the backend. `jit=True` compiles with `jax.jit` or `torch.compile`.

## How it works

The three steps of the simulation are shared:

- **TCC.** `_vector_pupil` and `_tcc` build the TCC matrix with `where`,
  `stack` and matrix products, over the source points 128 at a time
  (`source_batch_size`). JAX loops over the batches with `jax.lax.scan`, and
  numpy and PyTorch with a Python loop.
- **Coherent modes.** `_eigh` computes the eigenvectors. numpy uses
  `scipy.linalg.eigh` and asks for the leading 25 only. JAX uses
  `jax.scipy.linalg.eigh` and PyTorch `torch.linalg.eigh`, which compute every
  eigenvector; the leading 25 are then taken. scipy 1.18's `eigh` does not take
  JAX or PyTorch arrays, so no patched scipy is needed for this.
- **Aerial image.** `_propagate` filters the mask with one mode at a time with
  `scipy.fft`, which hands JAX and PyTorch arrays to their own FFTs. With JAX
  the loop over the modes is a `lax.scan` in one compiled function.

Sampling the source, checking the inputs, choosing how many modes to keep,
the warnings and the normalization run on the host with numpy for every
backend. The modes are cached per size, configuration, backend and device.
`array_backend` imports the backend, turns on float64 in JAX and picks the
device. All backends compute in float64 and complex128.

## Accuracy

[`tests/reference_impl/`](../tests/reference_impl/README.md) is a copy of the
numpy-only `simulator.py` and `lithography.py` from before this
implementation, at `3971ccf`, kept unchanged.
[`tests/test_reference_impl.py`](../tests/test_reference_impl.py) compares
every backend with it, with `rtol=1e-14` and `atol=1e-15`: numpy, and JAX and
PyTorch with and without `jit`, on the CPU and on CUDA if there is a GPU. The
cases cover odd and even grids, positive and negative defocus, and several
masks. The copy is itself checked against the images in `tests/reference.npz`.

`--compare-backends` and `--focus-sweep` check every timed image against the
numpy image at the same tolerance, before a time is reported. A failed check
stops the run. The inputs copied to a device are checked to be equal to the
originals outside the timed sections. The eigenvectors themselves are not
compared, because their phases, and the basis within a degenerate eigenvalue,
are not unique.

## Timing

Timers stop after the result is ready on the device, or copied to numpy.
The first JAX pass includes compilation. Only numpy is given FFT `workers`;
JAX and PyTorch use their own threads. The numpy backend asks LAPACK for 25
eigenvectors, and the others compute all of them, so the eigensolves are not
the same algorithm.

The results on an RTX 2060 are in the [JAX](jax-variants.md#2-compute) and
[PyTorch](pytorch.md#timings) reports.
