"""PyTorch version of simulator.py.

propagate() is the last step: filter the mask with each coherent mode and add
up the intensities. build_modes() is the optical setup: assemble the TCC and
take its leading eigenvectors. Both use float64 and complex128 like the NumPy
and SciPy path, so the images agree to rounding error.

build_modes() differs from simulator.py in one way: torch.linalg.eigh computes
every eigenvector of the TCC, where SciPy is asked for the leading ones only.

Nothing is compiled: PyTorch runs each operation as it is called. On a GPU it
returns before the work is done, so call synchronize() or copy the result to
NumPy before stopping a timer.

PyTorch is imported when a function here is first called, so importing this
module does not need it.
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
def _torch():
    import torch

    return torch


def select_device(name: str = "auto"):
    """Return (device, note) for "cpu", "cuda" or "auto".

    "cuda" raises RuntimeError without a usable NVIDIA GPU. "auto" falls back
    to the CPU and says why in the note.
    """
    if name not in DEVICES:
        raise ValueError(f"device must be one of {DEVICES}")
    torch = _torch()
    if name == "cpu":
        return torch.device("cpu"), "requested"
    reason = None
    if not torch.backends.cuda.is_built():
        reason = "this PyTorch build has no CUDA support"
    elif not torch.cuda.is_available():
        reason = "torch.cuda.is_available() is False"
    else:
        device = torch.device("cuda:0")
        try:
            # A build can see a GPU that it has no kernels for.
            torch.linalg.eigvalsh(torch.eye(2, dtype=torch.complex128, device=device))
            return device, "requested" if name == "cuda" else "found"
        except RuntimeError as error:
            reason = str(error).splitlines()[0]
    if name == "cuda":
        raise RuntimeError(f"no CUDA device is available to PyTorch: {reason}")
    return torch.device("cpu"), f"no CUDA device: {reason}"


def describe_torch() -> dict:
    """Report the PyTorch build and the devices it can see."""
    torch = _torch()
    available = torch.cuda.is_available()
    return {
        "version": torch.__version__,
        "cuda_built": torch.backends.cuda.is_built(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if available else None,
        "cuda_devices": [
            f"cuda:{index} {torch.cuda.get_device_name(index)}"
            for index in range(torch.cuda.device_count() if available else 0)
        ],
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "mkl": torch.backends.mkl.is_available(),
        "openmp": torch.backends.openmp.is_available(),
    }


def synchronize(device) -> None:
    """Wait until the device has finished its queued work."""
    if device.type == "cuda":
        _torch().cuda.synchronize(device)


@dataclass(frozen=True)
class DeviceModes:
    """Coherent modes held on one PyTorch device."""

    values: object
    modes: object
    start: int
    device: object


def _on_device(array: np.ndarray, device):
    # torch.tensor copies, so read-only NumPy arrays are accepted.
    return _torch().tensor(array, device=device)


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


def propagate(mask, prepared: DeviceModes):
    """Image a mask already on the device; the result stays on the device.

    Sum of |ifft2(shifted mode * fft2(mask))|^2 weighted by the eigenvalues.
    The modes are transformed one at a time, as in simulator.py.
    """
    torch = _torch()
    if mask.dtype != torch.float64:
        raise TypeError(f"mask must be float64, not {mask.dtype}")
    size, width, start = mask.shape[-1], prepared.modes.shape[-1], prepared.start
    options = {"dim": (-2, -1), "norm": "forward"}
    support = slice(start, start + width)
    with torch.no_grad():
        mask_fft = torch.fft.fft2(mask.to(torch.complex128), **options)
        aerial = mask.new_zeros((size, size))
        kernel = mask_fft.new_zeros((size, size))
        for value, mode in zip(prepared.values, prepared.modes):
            kernel[support, support] = mode
            spectrum = torch.fft.ifftshift(kernel, dim=(-2, -1)) * mask_fft
            field = torch.fft.ifft2(spectrum, **options)
            aerial.add_(field.real**2 + field.imag**2, alpha=value)
        aerial = aerial.clamp_(min=0)
    if aerial.device != mask.device or aerial.dtype != torch.float64:
        raise RuntimeError(
            f"result is {aerial.dtype} on {aerial.device}, "
            f"expected float64 on {mask.device}"
        )
    return aerial


def _vector_pupil(frequencies, wavelength, aperture, index):
    """The unpolarized TE+TM 3x2 vector pupil, as simulator._vector_pupil."""
    torch = _torch()
    fx, fy = frequencies[..., 0], frequencies[..., 1]
    inside = fx**2 + fy**2 <= (aperture / wavelength) ** 2 + 1e-30
    u, v = wavelength * fx, wavelength * fy
    radius = torch.hypot(u, v)
    axial = torch.sqrt(torch.clamp(index**2 - radius**2, min=0))
    off_axis = inside & (radius > 1e-15)
    on_axis = (inside & ~off_axis).to(torch.float64)
    safe = torch.where(off_axis, radius, 1.0)
    zero = torch.zeros_like(radius)

    def off(value):
        return torch.where(off_axis, value, 0.0)

    s = torch.stack((off(-v / safe), off(u / safe) + on_axis, zero), dim=-1)
    radial = torch.stack((off(u / safe) + on_axis, off(v / safe)), dim=-1)
    p = torch.stack(
        (
            off(u * axial / (index * safe)) + on_axis,
            off(v * axial / (index * safe)),
            off(-radius / index),
        ),
        dim=-1,
    )
    return s[..., :, None] * s[..., None, :2] + p[..., :, None] * radial[..., None, :]


def _tcc_eigh(frequencies, source, area, wavelength, aperture, index, coefficient):
    """Assemble the TCC from every source point at once and diagonalize it."""
    torch = _torch()
    shifted = source[:, None, :] + frequencies
    pupil = _vector_pupil(shifted, wavelength, aperture, index)
    radius_squared = torch.sum((shifted / (aperture / wavelength)) ** 2, dim=-1)
    angle = coefficient * (2 * radius_squared - 1)
    phase = torch.polar(torch.ones_like(angle), angle)
    pupil = pupil * phase[..., None, None]
    # Rows are (source point, field component); the two columns are the two
    # polarizations, which add incoherently.
    count = frequencies.shape[0]
    tcc = torch.zeros((count, count), dtype=torch.complex128, device=pupil.device)
    for polarization in range(2):
        rows = pupil[..., polarization].movedim(1, 2).reshape(-1, count)
        tcc = tcc + 0.5 * (rows.T @ rows.conj())
    tcc = tcc * area
    return torch.linalg.eigh(0.5 * (tcc + tcc.conj().T))


def build_modes(size: int, config: OpticalConfig, device) -> DeviceModes:
    """Build the coherent modes on a PyTorch device."""
    config.validate()
    frequencies, half_width = _kernel_grid(size, config)
    support_size = 2 * half_width + 1
    if support_size > size:
        raise ValueError("simulation field is too small for the optical support")
    source, area = _source_samples(config)
    with _torch().no_grad():
        values, vectors = _tcc_eigh(
            _on_device(frequencies, device),
            _on_device(source, device),
            area,
            config.wavelength_nm,
            config.numerical_aperture,
            config.medium_index,
            _defocus_coefficient(config),
        )
    # Eigenvalues ascend. The leading ones go to the host, which is a few
    # hundred kilobytes, to be selected and normalized as in simulator.py.
    keep = min(config.mode_count + 1, len(frequencies))
    values, modes, _ = _select_modes(
        values[-keep:].cpu().numpy(),
        vectors[:, -keep:].cpu().numpy(),
        len(frequencies),
        support_size,
        config,
    )
    return put_modes(values, modes, size, device)


SETUPS = ("scipy", "torch")


@lru_cache(maxsize=2)
def _cached_device_modes(
    size: int, config: OpticalConfig, device, setup: str
) -> DeviceModes:
    if setup == "torch":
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
    setup: str = "scipy",
) -> np.ndarray:
    """Simulate the aerial intensity of a square mask, propagating with PyTorch.

    setup chooses where the coherent modes are built: "scipy" on the CPU with
    simulator.py, "torch" on the device with build_modes().
    """
    if setup not in SETUPS:
        raise ValueError(f"setup must be one of {SETUPS}")
    mask = _validate_mask(mask)
    target, _ = select_device(device)
    prepared = _cached_device_modes(mask.shape[0], config, target, setup)
    aerial = propagate(put_mask(mask, target), prepared).cpu().numpy()
    if not np.all(np.isfinite(aerial)):
        raise RuntimeError("aerial image contains non-finite values")
    return aerial
