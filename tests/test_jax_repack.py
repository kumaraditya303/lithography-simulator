"""Tests of the metadata change made by variants/jax/repack.py."""

from pathlib import Path
import sys

import pytest

pytest.importorskip("packaging")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "variants" / "jax"))
repack = pytest.importorskip("repack")

HEAD = """Metadata-Version: 2.4
Name: jax
Version: 1.0
Requires-Dist: jaxlib<=1.0,>=1.0
Requires-Dist: numpy>=2.2
Provides-Extra: tpu
Requires-Dist: libtpu==0.0.55.*; extra == "tpu"
Provides-Extra: cuda
Requires-Dist: jax-cuda12-plugin[with-cuda]<=1.0,>=1.0; extra == "cuda"
Provides-Extra: cuda12
Requires-Dist: jaxlib<=1.0,>=1.0; extra == "cuda12"
Requires-Dist: jax-cuda12-plugin[with-cuda]<=1.0,>=1.0; extra == "cuda12"
Provides-Extra: cuda13
Requires-Dist: jax-cuda13-plugin[with-cuda]<=1.0,>=1.0; extra == 'cuda13'
Provides-Extra: cuda12-local
Requires-Dist: jax-cuda12-plugin<=1.0,>=1.0; extra == "cuda12-local"
Provides-Extra: cuda13-local
Requires-Dist: jax-cuda13-plugin<=1.0,>=1.0; extra == "cuda13-local"
Provides-Extra: rocm
Requires-Dist: jax-rocm7-plugin[device-all,with-rocm]==1.0.*; extra == "rocm\""""
BODY = '\n\n# JAX\n\nRequires-Dist: not-a-header; extra == "cuda12"\n'


def test_cuda_extras_become_variant_requirements():
    lines = repack.transform_metadata(HEAD + BODY).partition("\n\n")[0].split("\n")
    assert lines == [
        "Metadata-Version: 2.4",
        "Name: jax",
        "Version: 1.0",
        "Requires-Dist: jaxlib<=1.0,>=1.0",
        "Requires-Dist: numpy>=2.2",
        "Provides-Extra: tpu",
        'Requires-Dist: libtpu==0.0.55.*; extra == "tpu"',
        'Requires-Dist: jaxlib<=1.0,>=1.0; variant_label == "cu12"',
        'Requires-Dist: jax-cuda12-plugin[with-cuda]<=1.0,>=1.0; variant_label == "cu12"',
        'Requires-Dist: jax-cuda13-plugin[with-cuda]<=1.0,>=1.0; variant_label == "cu13"',
        "Provides-Extra: rocm",
        'Requires-Dist: jax-rocm7-plugin[device-all,with-rocm]==1.0.*; extra == "rocm"',
    ]


def test_description_is_untouched():
    assert repack.transform_metadata(HEAD + BODY).endswith(BODY)


def test_variant_requirements_equal_the_extras():
    new = repack.transform_metadata(HEAD + BODY)
    plain = repack.requirements(HEAD)
    assert repack.requirements(new) == plain
    assert repack.requirements(new, label="null") == plain
    for extra, label in repack.EXTRA_TO_LABEL.items():
        assert repack.requirements(new, label=label) == repack.requirements(
            HEAD, extra=extra
        )
    assert repack.requirements(new, label="cu12") != repack.requirements(
        new, label="cu13"
    )


@pytest.mark.parametrize(
    "marker",
    [
        'extra == "cuda12" and sys_platform == "linux"',
        'extra == "cuda12" or extra == "cuda13"',
        'extra != "cuda12"',
        '"cuda12" == extra',
    ],
)
def test_other_marker_forms_are_refused(marker):
    text = HEAD + f"\nRequires-Dist: extra-thing; {marker}"
    with pytest.raises(ValueError, match="unexpected marker"):
        repack.transform_metadata(text)


def test_a_missing_extra_is_refused():
    text = HEAD.replace("Provides-Extra: cuda13\n", "")
    with pytest.raises(ValueError, match="no extras"):
        repack.transform_metadata(text)
