"""JAX version of simulator.py.

propagate() is the last step: filter the mask with each coherent mode and add
up the intensities. build_modes() is the optical setup: assemble the TCC and
take its leading eigenvectors. Both use float64 and complex128 like the NumPy
and SciPy path, so the images agree to rounding error.

build_modes() differs from simulator.py in one way: jax.numpy.linalg.eigh
computes every eigenvector of the TCC, where SciPy is asked for the leading
ones only.

JAX is imported when a function here is first called, so importing this module
does not need it.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from simulator import (
    DEFAULT_CONFIG,
    OpticalConfig,
    _defocus_coefficient,
    _kernel_grid,
    _select_modes,
    _source_samples,
    _validate_mask,
    coherent_modes,
    support_start,
)

DEVICES = ("cpu", "cuda", "auto")


@lru_cache(maxsize=1)
def _jax():
    import jax

    # Must be set before any array is made: JAX defaults to 32-bit floats.
    jax.config.update("jax_enable_x64", True)
    return jax


def select_device(name: str = "auto"):
    """Return (device, note) for "cpu", "cuda" or "auto".

    "cuda" raises RuntimeError without a usable NVIDIA GPU. "auto" falls back
    to the CPU and says why in the note.
    """
    if name not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}")
    jax = _jax()
    if name == "cpu":
        return jax.devices("cpu")[0], "requested"
    try:
        return jax.devices("cuda")[0], "requested" if name == "cuda" else "found"
    except RuntimeError as error:
        reason = str(error).splitlines()[0]
        if name == "cuda":
            raise RuntimeError(f"no CUDA device is available to JAX: {reason}")
        return jax.devices("cpu")[0], f"no CUDA device: {reason}"


def describe_jax() -> dict:
    """Report JAX versions and the devices it can see."""
    import importlib.metadata

    jax = _jax()
    versions = {}
    for name in ("jax", "jaxlib", "jax-cuda12-plugin", "jax-cuda13-plugin"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    try:
        cuda = [str(device) for device in jax.devices("cuda")]
    except RuntimeError:
        cuda = []
    return {
        "versions": versions,
        "x64_enabled": bool(jax.config.jax_enable_x64),
        "default_backend": jax.default_backend(),
        "cpu_devices": [str(device) for device in jax.devices("cpu")],
        "cuda_devices": cuda,
    }


def _image(mask, values, modes, start: int, scan: bool):
    """Sum of |ifft2(shifted mode * fft2(mask))|^2 weighted by the eigenvalues."""
    jax = _jax()
    jnp = jax.numpy
    size, width = mask.shape[-1], modes.shape[-1]
    options = {"axes": (-2, -1), "norm": "forward"}
    mask_fft = jnp.fft.fft2(mask.astype(jnp.complex128), **options)

    def add_mode(aerial, item):
        value, mode = item
        kernel = jnp.zeros((size, size), dtype=jnp.complex128)
        kernel = kernel.at[start : start + width, start : start + width].set(mode)
        spectrum = jnp.fft.ifftshift(kernel, axes=(-2, -1)) * mask_fft
        field = jnp.fft.ifft2(spectrum, **options)
        return aerial + value * (field.real**2 + field.imag**2), None

    aerial = jnp.zeros((size, size), dtype=jnp.float64)
    if scan:
        aerial, _ = jax.lax.scan(add_mode, aerial, (values, modes))
    else:
        for item in zip(values, modes):
            aerial, _ = add_mode(aerial, item)
    return jnp.maximum(aerial, 0)


@lru_cache(maxsize=8)
def _compiled(start: int):
    """One jitted function per support position; JAX caches it per shape."""
    return _jax().jit(
        lambda mask, values, modes: _image(mask, values, modes, start, True)
    )


@dataclass(frozen=True)
class DeviceModes:
    """Coherent modes held on one JAX device."""

    values: object
    modes: object
    start: int
    device: object


def _on_device(array, device):
    placed = _jax().device_put(array, device)
    if placed.device != device:
        raise RuntimeError(f"array is on {placed.device}, not on {device}")
    return placed


def put_modes(values: np.ndarray, modes: np.ndarray, size: int, device) -> DeviceModes:
    """Copy prepared modes to a device, once per optical setting."""
    if values.dtype != np.float64 or modes.dtype != np.complex128:
        raise TypeError("modes must be float64 eigenvalues and complex128 kernels")
    return DeviceModes(
        _on_device(values, device),
        _on_device(modes, device),
        support_start(size, modes),
        device,
    )


def put_mask(mask: np.ndarray, device):
    """Copy a validated float64 mask to a device."""
    return _on_device(np.asarray(mask, dtype=np.float64), device)


def propagate(mask, prepared: DeviceModes, *, jit: bool = True):
    """Image a mask already on the device; the result stays on the device.

    JAX returns before the work is done. Call jax.block_until_ready on the
    result, or convert it to NumPy, before stopping a timer.
    """
    if mask.dtype != np.float64:
        raise TypeError(f"mask must be float64, not {mask.dtype}")
    if jit:
        aerial = _compiled(prepared.start)(mask, prepared.values, prepared.modes)
    else:
        aerial = _image(mask, prepared.values, prepared.modes, prepared.start, False)
    if aerial.device != prepared.device or aerial.dtype != np.float64:
        raise RuntimeError(
            f"result is {aerial.dtype} on {aerial.device}, "
            f"expected float64 on {prepared.device}"
        )
    return aerial


def _vector_pupil(frequencies, wavelength, aperture, index):
    """The unpolarized TE+TM 3x2 vector pupil, as simulator._vector_pupil."""
    jnp = _jax().numpy
    fx, fy = frequencies[..., 0], frequencies[..., 1]
    inside = fx**2 + fy**2 <= (aperture / wavelength) ** 2 + 1e-30
    u, v = wavelength * fx, wavelength * fy
    radius = jnp.hypot(u, v)
    axial = jnp.sqrt(jnp.maximum(index**2 - radius**2, 0))
    off_axis = inside & (radius > 1e-15)
    on_axis = (inside & ~off_axis).astype(jnp.float64)
    safe = jnp.where(off_axis, radius, 1.0)
    zero = jnp.zeros_like(radius)

    def off(value):
        return jnp.where(off_axis, value, 0.0)

    s = jnp.stack((off(-v / safe), off(u / safe) + on_axis, zero), axis=-1)
    radial = jnp.stack((off(u / safe) + on_axis, off(v / safe)), axis=-1)
    p = jnp.stack(
        (
            off(u * axial / (index * safe)) + on_axis,
            off(v * axial / (index * safe)),
            off(-radius / index),
        ),
        axis=-1,
    )
    return s[..., :, None] * s[..., None, :2] + p[..., :, None] * radial[..., None, :]


def _tcc_eigh(frequencies, source, area, wavelength, aperture, index, coefficient):
    """Assemble the TCC from every source point at once and diagonalize it."""
    jnp = _jax().numpy
    shifted = source[:, None, :] + frequencies
    pupil = _vector_pupil(shifted, wavelength, aperture, index)
    radius_squared = jnp.sum((shifted / (aperture / wavelength)) ** 2, axis=-1)
    phase = jnp.exp(1j * coefficient * (2 * radius_squared - 1))
    pupil = pupil * phase[..., None, None]
    # Rows are (source point, field component); the two columns are the two
    # polarizations, which add incoherently.
    count = frequencies.shape[0]
    tcc = jnp.zeros((count, count), dtype=jnp.complex128)
    for polarization in range(2):
        rows = jnp.moveaxis(pupil[..., polarization], 1, 2).reshape(-1, count)
        tcc = tcc + 0.5 * (rows.T @ rows.conj())
    tcc = tcc * area
    return jnp.linalg.eigh(0.5 * (tcc + tcc.conj().T))


@lru_cache(maxsize=1)
def _compiled_tcc_eigh():
    return _jax().jit(_tcc_eigh)


def build_modes(size: int, config: OpticalConfig, device) -> DeviceModes:
    """Build the coherent modes on a JAX device.

    Scalars of the optics are arguments of the compiled function, so a focus
    sweep compiles once per grid size.
    """
    config.validate()
    frequencies, half_width = _kernel_grid(size, config)
    support_size = 2 * half_width + 1
    if support_size > size:
        raise ValueError("simulation field is too small for the optical support")
    source, area = _source_samples(config)
    values, vectors = _compiled_tcc_eigh()(
        _on_device(frequencies, device),
        _on_device(source, device),
        area,
        config.wavelength_nm,
        config.numerical_aperture,
        config.medium_index,
        _defocus_coefficient(config),
    )
    if values.device != device:
        raise RuntimeError(f"eigenvalues are on {values.device}, not on {device}")
    # Eigenvalues ascend. The leading ones go to the host, which is a few
    # hundred kilobytes, to be selected and normalized as in simulator.py.
    keep = min(config.mode_count + 1, len(frequencies))
    values, modes, _ = _select_modes(
        np.asarray(values[-keep:]),
        np.asarray(vectors[:, -keep:]),
        len(frequencies),
        support_size,
        config,
    )
    return put_modes(values, modes, size, device)


SETUPS = ("scipy", "jax")


@lru_cache(maxsize=2)
def _cached_device_modes(
    size: int, config: OpticalConfig, device, setup: str
) -> DeviceModes:
    if setup == "jax":
        return build_modes(size, config, device)
    values, modes = coherent_modes(size, config)
    return put_modes(values, modes, size, device)


def clear_device_cache() -> None:
    """Forget the modes held on devices."""
    _cached_device_modes.cache_clear()


def simulate_aerial_image(
    mask: np.ndarray,
    config: OpticalConfig = DEFAULT_CONFIG,
    *,
    device: str = "cpu",
    jit: bool = True,
    setup: str = "scipy",
) -> np.ndarray:
    """Simulate the aerial intensity of a square mask, propagating with JAX.

    setup chooses where the coherent modes are built: "scipy" on the CPU with
    simulator.py, "jax" on the device with build_modes().
    """
    if setup not in SETUPS:
        raise ValueError(f"setup must be one of {SETUPS}")
    mask = _validate_mask(mask)
    target, _ = select_device(device)
    prepared = _cached_device_modes(mask.shape[0], config, target, setup)
    aerial = np.asarray(propagate(put_mask(mask, target), prepared, jit=jit))
    if not np.all(np.isfinite(aerial)):
        raise RuntimeError("aerial image contains non-finite values")
    return aerial
