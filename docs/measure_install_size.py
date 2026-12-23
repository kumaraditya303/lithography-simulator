"""Record the installed size of each benchmark environment in docs/data.

For each environment, the packages which a run needs are found from the
requirements of its root packages, and the sizes of their files are added up
from the RECORD of each package. Python itself, `.pyc` files and other
packages in the environment, such as pytest, are not counted. Sizes are in MB
(1e6 bytes).

    python3 docs/measure_install_size.py

The environments are the `.venv-*` directories named below, at the top of the
repository. The site's data files have to be written again afterwards.
"""

from __future__ import annotations

from importlib.metadata import distributions
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "docs" / "data"
NOTE = (
    "Installed size in MB (1e6 bytes) of the packages a run needs, added up from "
    "their RECORD files by docs/measure_install_size.py. Python, .pyc files and "
    "test tools are not counted."
)
BASE = ["numpy", "scipy", "array-api-compat"]
INTEL = "mkl|intel-openmp|intel-cmplr-lib-ur|tbb|tcmlib|umf"

# Parts of a bar: (name, pattern). A file belongs to the first part whose
# pattern matches "<package>" or "<package>/<top directory>".
BLAS_PARTS = [
    ("OpenBLAS and Fortran runtime", r"(numpy|scipy)/\1\.libs|scipy-openblas64"),
    ("MKL and Intel runtime", INTEL),
    ("numpy", "numpy"),
    ("scipy", "scipy"),
]
JAX_PARTS = [
    ("numpy and scipy", "numpy|scipy"),
    ("JAX", "jax|jaxlib|ml-dtypes|opt-einsum"),
    ("CUDA plugin", "jax-cuda13-.*"),
    ("NVIDIA libraries", "nvidia-.*"),
]
TORCH_PARTS = [
    ("numpy and scipy", "numpy|scipy"),
    ("torch", "torch"),
    ("triton", "triton"),
    ("NVIDIA libraries", "nvidia-.*|cuda-.*|cupti-python"),
]
# File, path of the environments in it, parts, then (key, venv, extra roots).
FILES = [
    ("benchmark.json", "wheels", BLAS_PARTS, [
        ("pypi", ".venv-pypi", []),
        ("index", ".venv-variant", []),
        ("shared", ".venv-v3", ["scipy-openblas64"]),
        ("mkl", ".venv-mkl", ["mkl"]),
    ]),
    ("jax-benchmark.json", "environments", JAX_PARTS, [
        ("cpu", ".venv-jax-cpu", ["jax"]),
        ("cuda13", ".venv-jax-variant-cu13", ["jax", "jax-cuda13-plugin[with-cuda]"]),
    ]),
    ("torch-benchmark.json", "environments", TORCH_PARTS, [
        ("cpu", ".venv-torch-cpu", ["torch"]),
        ("cu134", ".venv-torch-cu134", ["torch"]),
    ]),
]


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def needed(installed: dict, roots: list[str]) -> set[str]:
    """The installed packages which the roots require, with their extras."""
    found: dict[str, set[str]] = {}
    todo = [(normalize(r.split("[")[0]), set(re.findall(r"[\w-]+", r.partition("[")[2]))) for r in roots]
    while todo:
        name, extras = todo.pop()
        if name not in installed or (name in found and extras <= found[name]):
            continue
        found[name] = found.get(name, set()) | extras
        for line in installed[name].requires or []:
            requirement, _, marker = line.partition(";")
            wanted = re.findall(r"""extra\s*==\s*["']([^"']+)""", marker)
            if wanted and not set(wanted) & found[name]:
                continue
            match = re.match(r"\s*([\w.-]+)\s*(?:\[([^\]]*)\])?", requirement)
            todo.append((normalize(match[1]), set(re.findall(r"[\w-]+", match[2] or ""))))
    return set(found)


def measure(venv: str, roots: list[str], parts: list[tuple[str, str]]) -> dict:
    site = next((ROOT / venv).glob("lib/python*/site-packages"))
    installed = {normalize(d.metadata["Name"]): d for d in distributions(path=[str(site)])}
    names = needed(installed, BASE + roots)
    sizes = dict.fromkeys([name for name, _ in parts] + ["Other packages"], 0)
    counted = set()
    for name in names:
        for file in installed[name].files or []:
            # A RECORD can list a file twice, and a file can have two names.
            path = Path(os.path.normpath(site / file))
            if path.suffix == ".pyc" or not path.is_file() or path.is_symlink():
                continue
            inode = path.stat().st_ino
            if inode in counted:
                continue
            counted.add(inode)
            key = f"{name}/{file.parts[0]}"
            part = next((p for p, pattern in parts if re.fullmatch(pattern, key) or re.fullmatch(pattern, name)), "Other packages")
            sizes[part] += path.stat().st_size
    return {
        "packages": len(names),
        "total_mb": round(sum(sizes.values()) / 1e6, 1),
        "parts": [{"name": part, "mb": round(size / 1e6, 1)} for part, size in sizes.items() if size],
    }


def main() -> None:
    for filename, section, parts, environments in FILES:
        path = DATA / filename
        data = json.loads(path.read_text())
        data["install_size_note"] = NOTE
        for key, venv, roots in environments:
            size = data[section][key]["install_size"] = measure(venv, roots, parts)
            print(f"{filename} {key}: {size['total_mb']} MB in {size['packages']} packages")
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
