# Computational lithography with wheel variants

`lithography.py` simulates the image that a photomask projects onto a wafer. It
is a small, real NumPy and SciPy workload, used here to try out
[wheel variants](https://peps.python.org/pep-0825/) in uv.

```sh
uv run lithography.py
uv run lithography.py --size 1024 --mask contacts --focus-nm -60 0 60 \
  --output-dir results/demo --preview
uv run lithography.py --self-test
uv run lithography.py --describe-environment
```

This uses ordinary wheels from PyPI. Python 3.12 or later is required.

## With wheel variants

```sh
uv run experiments/lithography_variants.py --size 1024
```

This runs the same script with NumPy and SciPy from the experimental WheelNext
index. It has been tested with uv 0.13.15 on macOS arm64, where uv selects the
Accelerate builds. The output names the variant of each package.

Use this file rather than adding `--preview-features wheel-variants --index ...`
to the ordinary command: uv reuses the script's existing environment and silently
ignores those options. See [docs/uv-feedback.md](docs/uv-feedback.md).

## The model

The mask is illuminated at 193 nm through an immersion lens (NA 1.35) by four
off-axis source poles. The script:

1. builds the transmission cross-coefficient (TCC) matrix, using BLAS;
2. finds its leading 24 eigenvectors, the coherent modes, using LAPACK;
3. filters the mask with each mode, using SciPy's complex 2-D FFTs, and sums the
   intensities.

Intensity is relative to a fully clear mask. "Michelson contrast" is
`(max - min) / (max + min)` over the whole image, and the area fraction counts
pixels at or above `--threshold`.

The settings are nominal. There is no resist or etch model, and nothing is
calibrated to a real process. The field is periodic, so features at one edge
affect the opposite edge. Built-in masks are clear features on an opaque field,
and the script warns if the pitch does not divide the field.

## Output

Files are only written with `--output-dir`, which must be new or empty:

| File | Contents |
|---|---|
| `mask.npy`, `aerial-NNN.npy` | Mask, and one float64 image per focus value |
| `summary.json` | Settings and metrics |
| `timings.json` | Every timed run, by phase, and whether its modes were cached |
| `environment.json` | Python, packages, variants and BLAS configuration (includes local paths) |
| `aerial-NNN.pgm` | With `--preview`: 8-bit image, scaled so its maximum is white |

The first run at each focus value is cold: it builds the modes. `--repeat` adds
warm runs, and `--warmup` discards initial ones. Runs estimated to need more than
`--max-memory-gib` (4) are refused. 1024 pixels used about 0.25 GiB and 2048
about 1.6 GiB.

## Tests

```sh
uv run --no-project --with numpy==2.5.4 --with scipy==1.18.1 --with pytest \
  python -m pytest tests
```

## More

- [Status and results](docs/status.md)
- [Available variant wheels](docs/variant-inventory.md)
- [Feedback for uv](docs/uv-feedback.md), with an
  [installer-only reproducer](experiments/stage0/reproduce.sh). To report a
  problem, include its output.
- [`--variants-target` experiments](experiments/stage0/variants-target.sh),
  for uv 0.13.16 or later
- [NumPy and SciPy start two OpenBLAS thread pools](docs/openblas-thread-pools.md),
  and how one shared OpenBLAS package would fix it
- [Draft comment for uv issue #22043](docs/uv-issue-22043-comment.md)
- [Provenance](docs/provenance.md): the optical model is adapted from
  Terminal-Bench-Science under the Apache License 2.0.
