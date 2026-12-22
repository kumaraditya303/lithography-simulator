"""Repack the upstream jax wheel as null and cu13 wheel variants.

Only the dependency metadata changes. The requirements of the "cuda13" extra
become requirements of the cu13 variant:

  Requires-Dist: jax-cuda13-plugin[with-cuda]<=V,>=V; extra == "cuda13"
  Requires-Dist: jax-cuda13-plugin[with-cuda]<=V,>=V; variant_label == "cu13"

so that plain "jax==V" asks for the CUDA plugin on the hosts where an
installer selects the CUDA variant. Both wheels get the same METADATA, and
every other file is the upstream one. The CUDA extras are removed (REMOVED
below): "jax[cuda13]" is not supported with these wheels. There is no CUDA 12
variant, so a host whose driver supports CUDA 12 only gets the null variant.

These are experimental local wheels and not JAX releases. Do not publish them.

Usage: python repack.py [--version 0.12.2] [--out variants/work/jax]
Writes OUT/original, OUT/staged, OUT/variants, OUT/index and OUT/manifest.json.
"""

from __future__ import annotations

import argparse
from importlib.metadata import version as installed_version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request

from packaging.requirements import Requirement

from wheeltools import (
    HERE,
    SOURCE_DATE_EPOCH,
    VARIANTS,
    check_record,
    make_index,
    make_variants,
    read_wheel,
    sha256_hex,
)

# extra -> the variant label which takes over its requirements.
EXTRA_TO_LABEL = {"cuda13": "cu13"}
# Extras removed without a replacement: CUDA 12 has no variant here ("cuda" is
# the same as "cuda12"), and the -local ones use a CUDA toolkit installed
# outside the environment.
REMOVED = {"cuda", "cuda12", "cuda12-local", "cuda13-local"}

_SIMPLE_EXTRA = re.compile(r"""extra\s*==\s*["']([A-Za-z0-9._-]+)["']""")


def transform_metadata(text: str) -> str:
    """Return METADATA with the CUDA extras turned into variant requirements.

    Lines are edited as text so that nothing else is reformatted. Raises
    ValueError on a marker that is not the plain `extra == "name"` form for one
    of the extras handled here.
    """
    head, separator, body = text.partition("\n\n")
    handled = set(EXTRA_TO_LABEL) | REMOVED
    seen = set()
    lines = []
    for line in head.split("\n"):
        key, _, value = line.partition(": ")
        if key == "Provides-Extra" and value.strip() in handled:
            seen.add(value.strip())
            continue
        if key != "Requires-Dist":
            lines.append(line)
            continue
        requirement, _, marker = value.partition(";")
        Requirement(value)  # the upstream line must be valid
        named = set(re.findall(r"""["']([A-Za-z0-9._-]+)["']""", marker)) & handled
        if "extra" not in marker or not named:
            lines.append(line)
            continue
        match = _SIMPLE_EXTRA.fullmatch(marker.strip())
        if not match:
            raise ValueError(f"unexpected marker on a CUDA extra: {line!r}")
        extra = match.group(1)
        if extra in EXTRA_TO_LABEL:
            label = EXTRA_TO_LABEL[extra]
            lines.append(
                f'Requires-Dist: {requirement.strip()}; variant_label == "{label}"'
            )
    missing = handled - seen
    if missing:
        raise ValueError(f"upstream metadata has no extras {sorted(missing)}")
    return "\n".join(lines) + separator + body


def requirements(text: str, *, extra: str | None = None, label: str | None = None):
    """Return the requirement strings active for an extra or a variant label.

    A marker-free requirement is always active. Used to check the repacked
    metadata against upstream; other markers (there are none in jax) raise.
    """
    active = set()
    for line in text.partition("\n\n")[0].split("\n"):
        if not line.startswith("Requires-Dist: "):
            continue
        requirement, _, marker = line.removeprefix("Requires-Dist: ").partition(";")
        marker = marker.strip()
        if not marker:
            active.add(requirement.strip())
            continue
        match = re.fullmatch(r"""(extra|variant_label)\s*==\s*["'](.+)["']""", marker)
        if not match:
            raise ValueError(f"unsupported marker: {line!r}")
        wanted = extra if match.group(1) == "extra" else label
        if match.group(2) == wanted:
            active.add(requirement.strip())
    return active


def download(version: str, directory: Path) -> tuple[Path, dict]:
    """Download the jax wheel from PyPI and check it against PyPI's hash."""
    with urllib.request.urlopen(f"https://pypi.org/pypi/jax/{version}/json") as reply:
        release = json.load(reply)
    entries = [file for file in release["urls"] if file["filename"].endswith(".whl")]
    if len(entries) != 1:
        raise RuntimeError(f"expected one jax wheel, PyPI lists {len(entries)}")
    (entry,) = entries
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / entry["filename"]
    if not path.is_file():
        urllib.request.urlretrieve(entry["url"], path)
    if sha256_hex(path) != entry["digests"]["sha256"]:
        raise RuntimeError(f"{path.name} does not match the hash on PyPI")
    return path, entry


def stage(original: Path, work: Path) -> Path:
    """Write an ordinary wheel with the transformed METADATA and a new RECORD."""
    for name in ("unpacked", "staged"):
        if (work / name).exists():
            shutil.rmtree(work / name)
    wheel = [sys.executable, "-m", "wheel"]
    subprocess.run(
        [*wheel, "unpack", "-d", str(work / "unpacked"), str(original)],
        check=True, capture_output=True,
    )  # fmt: skip
    (tree,) = (work / "unpacked").iterdir()
    (dist_info,) = tree.glob("*.dist-info")
    if any((dist_info / name).exists() for name in ("RECORD.jws", "RECORD.p7s")):
        raise RuntimeError("the upstream wheel is signed; refusing to repack it")
    metadata = dist_info / "METADATA"
    text = metadata.read_bytes().decode("utf-8")
    metadata.write_bytes(transform_metadata(text).encode("utf-8"))
    (work / "staged").mkdir()  # wheel pack does not create it
    # A fixed date in the archive, so that a rebuild gives the same bytes.
    subprocess.run(
        [*wheel, "pack", "-d", str(work / "staged"), str(tree)],
        check=True, capture_output=True,
        env=os.environ | {"SOURCE_DATE_EPOCH": SOURCE_DATE_EPOCH},
    )  # fmt: skip
    (staged,) = (work / "staged").glob("*.whl")
    return staged


def audit(original: Path, variants: dict[str, Path]) -> None:
    """Raise unless each variant is upstream plus the intended changes."""
    upstream = read_wheel(original)
    (metadata_name,) = [n for n in upstream if n.endswith(".dist-info/METADATA")]
    dist_info = metadata_name.rsplit("/", 1)[0]
    expected = transform_metadata(upstream[metadata_name].decode("utf-8"))

    plain = requirements(upstream[metadata_name].decode())
    if requirements(expected) != plain or requirements(expected, label="null") != plain:
        raise RuntimeError("the null variant's requirements differ from plain jax")
    for extra, label in EXTRA_TO_LABEL.items():
        want = requirements(upstream[metadata_name].decode(), extra=extra)
        if requirements(expected, label=label) != want:
            raise RuntimeError(f"{label} requirements differ from jax[{extra}]")

    changed = {metadata_name, f"{dist_info}/RECORD"}
    for label, path in variants.items():
        check_record(path)
        files = read_wheel(path)
        variant_name = f"{dist_info}/variant.json"
        if set(files) != set(upstream) | {variant_name}:
            raise RuntimeError(f"{path.name}: file list differs from upstream")
        for name, data in upstream.items():
            if name not in changed and files[name] != data:
                raise RuntimeError(f"{path.name}: {name} differs from upstream")
        if files[metadata_name].decode("utf-8") != expected:
            raise RuntimeError(f"{path.name}: METADATA is not the transformed one")
        described = json.loads(files[variant_name])["variants"]
        if list(described) != [label]:
            raise RuntimeError(f"{path.name}: variant.json describes {list(described)}")
        properties = [
            f"{namespace} :: {feature} :: {value}"
            for namespace, features in described[label].items()
            for feature, values in features.items()
            for value in values
        ]
        if sorted(properties) != sorted(VARIANTS[label]):
            raise RuntimeError(f"{path.name}: unexpected properties {properties}")


def _direct_url_commit(distribution: str) -> str | None:
    from importlib.metadata import distribution as find

    text = find(distribution).read_text("direct_url.json")
    return json.loads(text).get("vcs_info", {}).get("commit_id") if text else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default="0.12.2")
    parser.add_argument("--out", type=Path, default=HERE.parent / "work" / "jax")
    args = parser.parse_args()
    work = args.out.resolve()

    original, entry = download(args.version, work / "original")
    staged = stage(original, work)
    if (work / "variants").exists():
        shutil.rmtree(work / "variants")
    variants = make_variants(staged, work / "variants")
    audit(original, variants)
    make_index(work / "index", list(variants.values()))

    manifest = {
        "note": "Experimental local repack of jax. Not a JAX release.",
        "upstream": {
            "filename": original.name,
            "url": entry["url"],
            "sha256": sha256_hex(original),
            "size": original.stat().st_size,
        },
        "tools": {
            "python": sys.version.split()[0],
            "wheel": installed_version("wheel"),
            "packaging": installed_version("packaging"),
            "variantlib": _direct_url_commit("variantlib"),
            "nvidia-variant-provider": _direct_url_commit("nvidia-variant-provider"),
        },
        "variants": {
            label: {
                "filename": path.name,
                "sha256": sha256_hex(path),
                "size": path.stat().st_size,
                "properties": VARIANTS[label],
            }
            for label, path in variants.items()
        },
    }
    (work / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest["variants"], indent=2))
    print(f"index: {work / 'index'}")


if __name__ == "__main__":
    main()
