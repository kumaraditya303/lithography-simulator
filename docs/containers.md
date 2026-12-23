# Containers

uv selects wheel variants for the machine it runs on. A container image is
often built on a different machine from the one that will run it, so uv has to
be told which machine to select for. `--variants-target` names a TOML file
with the supported properties, and uv then uses that file and detects nothing.

[`capture_target.py`](../capture_target.py) writes the file. The
[`Dockerfile`](../Dockerfile) installs from it.

## Capture the target

On the machine that will run the container:

```sh
uv run capture_target.py > workstation.toml
```

The script asks the WheelNext variant providers for the x86-64 level, the Arm
version, and the CUDA version and GPU architecture. For an x86-64-v3 CPU
without an NVIDIA GPU, the file has:

```toml
[x86_64]
level = ["v3", "v2", "v1"]

[blas_lapack]
provider = ["openblas64", "openblas"]
```

Values are in order of preference. A property which is not in the file counts
as unsupported.

`blas_lapack` is a choice of library and not a property of the machine. It has
to be in the file because uv also ignores the values which numpy and scipy
declare for it. `--blas` replaces the list:

```sh
uv run capture_target.py --blas openblas > workstation.toml
```

MKL is not in the default list. On a CPU with AVX-512, uv would select the
index's MKL wheels without installing MKL
([astral-sh/uv#23931](https://github.com/astral-sh/uv/issues/23931)), and
`import numpy` would fail. With `--blas mkl,openblas`, `mkl` has to be added to
the install command.

## Build and run the image

With Apple's [`container`](https://github.com/apple/container) on a Mac, and
`workstation.toml` in the root of the repository:

```sh
container system start
container build --tag lithography .
container run --rm lithography --describe-environment
container run --rm lithography --self-test
```

The options after the image name are those of `src/lithography.py`.

The image architecture has to match the target. On an Apple silicon Mac the
default is arm64, and a target captured on an x86-64 machine needs:

```sh
container build --arch amd64 --tag lithography .
```

The image is based on Fedora, and runs this install command with Python 3.13:

```sh
uv pip install --preview-features wheel-variants \
    --variants-target workstation.toml --only-binary :all: \
    numpy==2.5.4 scipy==1.18.1 array-api-compat==1.16.0 jax
```

[`uv.toml`](../uv.toml) names the WheelNext index. The versions are pinned
because the index has variants of numpy 2.5.4 and not of 2.5.5: without the
pin, uv installs the ordinary wheel of 2.5.5. `jax` is the ordinary CPU wheel
from PyPI.

The numpy and scipy wheels are the index's `openblas` variants, which are
[no faster than PyPI's](variant-benchmark.md#reproducing-the-result). The
`x8664v3_openblas64` wheels behind the published result are not on the index.
