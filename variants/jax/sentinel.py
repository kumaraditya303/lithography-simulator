"""Build a tiny probe of whether an installer evaluates variant markers.

Writes a local index into <out>/index with three empty projects:

  lithography-variant-probe 1   null, cu12 and cu13 variants, all declaring
      Requires-Dist: lithography-cu12-sentinel==1 ; variant_label == "cu12"
      Requires-Dist: lithography-cu13-sentinel==1 ; variant_label == "cu13"
  lithography-cu12-sentinel 1   ordinary wheel
  lithography-cu13-sentinel 1   ordinary wheel

An installer that evaluates the markers installs the cu12 sentinel with the
cu12 variant, the cu13 sentinel with the cu13 variant, and neither with null.

Usage: python sentinel.py [OUT]     (default: variants/work/jax/sentinel)
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys

from wheeltools import HERE, make_index, make_variants, write_wheel

PROBE = "lithography_variant_probe"
SENTINELS = ("lithography_cu12_sentinel", "lithography_cu13_sentinel")
PROBE_REQUIRES = (
    'lithography-cu12-sentinel==1 ; variant_label == "cu12"',
    'lithography-cu13-sentinel==1 ; variant_label == "cu13"',
)


def empty_wheel(directory: Path, name: str, requires: tuple[str, ...] = ()) -> Path:
    metadata = [
        "Metadata-Version: 2.4",
        f"Name: {name.replace('_', '-')}",
        "Version: 1",
        "Summary: Empty wheel for a wheel variant marker probe",
        *(f"Requires-Dist: {requirement}" for requirement in requires),
    ]
    wheel = (
        "Wheel-Version: 1.0\nGenerator: sentinel.py\n"
        "Root-Is-Purelib: true\nTag: py3-none-any\n"
    )
    path = directory / f"{name}-1-py3-none-any.whl"
    write_wheel(
        path,
        {
            f"{name}-1.dist-info/METADATA": ("\n".join(metadata) + "\n").encode(),
            f"{name}-1.dist-info/WHEEL": wheel.encode(),
        },
    )
    return path


def main() -> None:
    default = HERE.parent / "work" / "jax" / "sentinel"
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    if out.exists():
        shutil.rmtree(out)
    (out / "plain").mkdir(parents=True)
    sentinels = [empty_wheel(out / "plain", name) for name in SENTINELS]
    probe = empty_wheel(out / "plain", PROBE, PROBE_REQUIRES)
    variants = make_variants(probe, out / "variants")
    make_index(out / "index", [*variants.values(), *sentinels])
    for path in sorted((out / "index").rglob("*")):
        if path.is_file():
            print(path.relative_to(out))


if __name__ == "__main__":
    main()
