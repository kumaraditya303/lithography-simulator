"""Helpers shared by repack.py and sentinel.py: write a wheel, turn it into
wheel variants with variantlib, check a wheel's RECORD, and make a local
package index that uv can read from a directory.

Run with the environment described in docs/jax-variants.md, which has wheel,
variantlib and nvidia-variant-provider installed.
"""

from __future__ import annotations

import base64
import calendar
import csv
import hashlib
import io
from pathlib import Path
import re
import shutil
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
PROVIDER_CONFIG = HERE / "pyproject.toml"

# label -> variant properties. The null variant has none. Several values of one
# feature are alternatives (PEP 825): a host needs to support one of them.
VARIANTS: dict[str, list[str]] = {
    "null": [],
    "cu12": [
        "nvidia :: cuda_version_lower_bound :: 12.0",
        "nvidia :: sm_arch :: 75_real",
    ],
    "cu13": [
        "nvidia :: cuda_version_lower_bound :: 13.0",
        "nvidia :: sm_arch :: 75_real",
        "nvidia :: sm_arch :: 80_real",
    ],
}


# Date stored for the archive members written here, so that a rebuild gives the
# same bytes. variantlib stamps variant.json with the time of the build.
ARCHIVE_DATE = (2026, 12, 18, 0, 0, 0)
SOURCE_DATE_EPOCH = str(calendar.timegm(ARCHIVE_DATE))


def _fix_variant_json_date(path: Path) -> None:
    with zipfile.ZipFile(path) as archive:
        members = [(info, archive.read(info)) for info in archive.infolist()]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for info, data in members:
            if info.filename.endswith(".dist-info/variant.json"):
                info.date_time = ARCHIVE_DATE
            archive.writestr(info, data)


def sha256_hex(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _record_hash(data: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return "sha256=" + digest.decode()


def write_wheel(path: Path, files: dict[str, bytes]) -> None:
    """Write a wheel from archive names and contents, adding its RECORD."""
    dist_info = {name.split("/")[0] for name in files if ".dist-info/" in name}
    if len(dist_info) != 1:
        raise ValueError(f"expected one .dist-info directory, found {dist_info}")
    record_name = f"{dist_info.pop()}/RECORD"
    rows = [(name, _record_hash(data), len(data)) for name, data in files.items()]
    rows.append((record_name, "", ""))
    record = io.StringIO()
    csv.writer(record, lineterminator="\n").writerows(rows)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
        archive.writestr(record_name, record.getvalue())


def read_wheel(path: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError(f"{path.name} has duplicate archive members")
        return {name: archive.read(name) for name in names if not name.endswith("/")}


def check_record(path: Path) -> None:
    """Raise unless RECORD lists every file once with its hash and size."""
    files = read_wheel(path)
    (record_name,) = [name for name in files if name.endswith(".dist-info/RECORD")]
    rows = list(csv.reader(files[record_name].decode().splitlines()))
    listed = [row[0] for row in rows]
    if len(listed) != len(set(listed)):
        raise ValueError(f"{path.name}: RECORD lists a file twice")
    if set(listed) != set(files):
        difference = sorted(set(listed) ^ set(files))
        raise ValueError(f"{path.name}: RECORD and archive differ: {difference}")
    for name, digest, size in rows:
        if name == record_name:
            continue
        data = files[name]
        if digest != _record_hash(data) or int(size) != len(data):
            raise ValueError(f"{path.name}: stale RECORD entry for {name}")


def make_variants(wheel: Path, out: Path) -> dict[str, Path]:
    """Make the null, cu12 and cu13 variants of one ordinary wheel."""
    out.mkdir(parents=True, exist_ok=True)
    variantlib = Path(sys.executable).with_name("variantlib")
    made = {}
    for label, properties in VARIANTS.items():
        command = [
            str(variantlib), "make-variant", "--no-isolation",
            "-f", str(wheel), "-o", str(out),
            "--pyproject-toml", str(PROVIDER_CONFIG),
        ]  # fmt: skip
        if properties:
            command += ["--variant-label", label]
            for item in properties:
                command += ["-p", item]
        else:
            command.append("--null-variant")
        subprocess.run(command, check=True, capture_output=True, text=True)
        path = out / f"{wheel.stem}-{label}.whl"
        if not path.is_file():
            raise RuntimeError(f"variantlib did not write {path.name}")
        _fix_variant_json_date(path)
        check_record(path)
        made[label] = path
    return made


def make_index(index: Path, wheels: list[Path]) -> None:
    """Write index/<project>/index.html for the wheels, with hashes.

    A project with variant wheels also gets <name>-<version>-variants.json,
    the file an installer reads to choose between them.
    """
    if index.exists():
        shutil.rmtree(index)
    projects: dict[str, list[Path]] = {}
    for wheel in wheels:
        name = re.sub(r"[-_.]+", "-", wheel.name.split("-")[0]).lower()
        projects.setdefault(name, []).append(wheel)
    variantlib = Path(sys.executable).with_name("variantlib")
    for name, members in projects.items():
        directory = index / name
        directory.mkdir(parents=True)
        for wheel in members:
            shutil.copy(wheel, directory)
        # Five dash-separated parts is an ordinary wheel, six has a label.
        if any(len(wheel.stem.split("-")) == 6 for wheel in members):
            subprocess.run(
                [str(variantlib), "generate-index-json", "-d", str(directory)],
                check=True, capture_output=True, text=True,
            )  # fmt: skip
        links = [
            f'<a href="{file.name}#sha256={sha256_hex(file)}">{file.name}</a><br>'
            for file in sorted(directory.iterdir())
        ]
        page = "<!DOCTYPE html><html><body>\n" + "\n".join(links) + "\n</body></html>\n"
        (directory / "index.html").write_text(page)
