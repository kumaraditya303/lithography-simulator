# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "aarch64-variant-provider==0.2.2",
#     "nvidia-variant-provider",
#     "packaging",
#     "x86-64-variant-provider==0.2.4",
# ]
#
# [tool.uv.sources]
# nvidia-variant-provider = { url = "https://wheelnext.github.io/nvidia-variant-provider/nvidia-variant-provider/nvidia_variant_provider-0.0.2-py3-none-any.whl" }
# ///
"""Print the wheel variant properties of this machine as a uv target file.

    uv run capture_target.py > workstation.toml

"uv pip install --variants-target workstation.toml" then selects the wheels
for this machine on any other one, for example while building a container.
See docs/containers.md.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Mapping
from datetime import date
import json
import platform
import re

Features = dict[str, list[str]]

# uv advertises at most 8.4a: code built for generic Armv8.5-A can use
# instructions which the operating system does not allow programs to run.
MAX_AARCH64 = (8, 4)


def cap_aarch64(versions: Iterable[str]) -> list[str]:
    """Drop the Arm versions above MAX_AARCH64, such as "8.6a" and "9.0a"."""

    def key(version: str) -> tuple[int, int]:
        major, _, minor = version.removesuffix("a").partition(".")
        return int(major), int(minor or 0)

    return [version for version in versions if key(version) <= MAX_AARCH64]


def detect() -> dict[str, Features]:
    """Ask the variant providers which properties this machine supports."""
    from aarch64_variant_provider.plugin import AArch64Plugin
    from nvidia_variant_provider.plugin import NvidiaVariantPlugin
    from x86_64_variant_provider.plugin import X8664Plugin

    plugins = {
        "x86_64": X8664Plugin,
        "aarch64": AArch64Plugin,
        "nvidia": NvidiaVariantPlugin,
    }
    target = {
        namespace: {
            config.name: list(config.values)
            for config in plugin.get_supported_configs()
        }
        for namespace, plugin in plugins.items()
    }
    if "version" in target["aarch64"]:
        target["aarch64"]["version"] = cap_aarch64(target["aarch64"]["version"])
    return target


def default_blas(system: str) -> list[str]:
    """BLAS libraries in order of preference.

    MKL is left out because uv does not install it with the wheels that need
    it (https://github.com/astral-sh/uv/issues/23931).
    """
    accelerate = ["accelerate"] if system == "Darwin" else []
    return [*accelerate, "openblas64", "openblas"]


def render(target: Mapping[str, Features], header: str) -> str:
    """Format the target as TOML, without namespaces that have no features."""
    tables = [f"# {header}"]
    for namespace, features in target.items():
        if features:
            # A JSON array of strings is also a TOML array.
            lines = [f"{name} = {json.dumps(v)}" for name, v in features.items()]
            tables.append("\n".join([f"[{namespace}]", *lines]))
    return "\n\n".join(tables) + "\n"


def blas_list(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",")]
    if not all(re.fullmatch(r"[a-z0-9_]+", name) for name in names):
        raise argparse.ArgumentTypeError(f"not a comma-separated list: {text!r}")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Print this machine's wheel variant properties as a uv target file."
    )
    parser.add_argument(
        "--blas",
        type=blas_list,
        metavar="NAMES",
        default=default_blas(platform.system()),
        help="BLAS libraries to accept, most preferred first, separated by "
        "commas (default: %(default)s)",
    )
    args = parser.parse_args()

    # A target file also replaces the properties that packages declare
    # themselves, so the BLAS libraries have to be listed.
    target = {**detect(), "blas_lapack": {"provider": args.blas}}
    header = f"Wheel variant target, {platform.machine()}, captured {date.today()}"
    print(render(target, header), end="")


if __name__ == "__main__":
    main()
