"""End-to-end tests that run the script."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import lithography as lith
import simulator as sim

SCRIPT = Path(lith.__file__)
SMALL = ["--size", "64", "--pixel-size-nm", "8"]


def run(*arguments, check=True):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, arguments)],
        capture_output=True,
        text=True,
        check=check,
    )


def test_focus_sweep_outputs(tmp_path):
    output = tmp_path / "run"
    sweep = ["--mask", "contacts", "--focus-nm", -60, 0, 60, "--repeat", 2]
    result = run(*SMALL, *sweep, "--preview", "--output-dir", output)
    assert "Michelson contrast" in result.stdout

    summary = json.loads((output / "summary.json").read_text())
    timings = json.loads((output / "timings.json").read_text())
    environment = json.loads((output / "environment.json").read_text())
    assert [r["focus_nm"] for r in summary["results"]] == [-60, 0, 60]
    assert environment["packages"]["numpy"]["version"] == np.__version__

    mask = np.load(output / "mask.npy")
    for entry in summary["results"]:
        image = np.load(output / entry["aerial"])
        config = sim.OpticalConfig(pixel_size_nm=8.0, defocus_nm=entry["focus_nm"])
        np.testing.assert_array_equal(image, sim.simulate_aerial_image(mask, config))
        assert entry["metrics"]["intensity_max"] == image.max()
        preview = (output / entry["preview"]).read_bytes()
        assert preview.startswith(b"P5\n64 64\n255\n") and max(preview[13:]) == 255
    for entry in timings["runs"]:
        cold, warm = entry["samples"]
        assert (cold["mode_cache"], warm["mode_cache"]) == ("miss", "hit")
        assert cold["phases"]["eigensolve"] > 0 and cold["phases"]["fft"] > 0
        assert sum(cold["phases"].values()) <= cold["total"]
        assert "eigensolve" not in warm["phases"]

    again = run(*SMALL, "--output-dir", output, check=False)
    assert again.returncode == 2 and "not an empty directory" in again.stderr


def test_warmup_and_mask_file(tmp_path):
    path = tmp_path / "mask.npy"
    np.save(path, np.eye(64))
    optics = ["--pixel-size-nm", "8", "--warmup", "1"]
    result = run("--mask-file", path, *optics)
    assert "mode cache hit" in result.stdout and "miss" not in result.stdout


def test_default_run_writes_nothing(tmp_path):
    subprocess.run(
        [sys.executable, str(SCRIPT), *SMALL], cwd=tmp_path, check=True
    )
    assert not list(tmp_path.iterdir())


def test_describe_environment():
    report = json.loads(run("--describe-environment").stdout)
    assert set(report["packages"]) == set(report["build_config"]) == {"numpy", "scipy"}


@pytest.mark.parametrize(
    "arguments, message",
    [
        (["--mask", "contacts", "--mask-file", "x.npy"], "not allowed with"),
        (["--mask-file", "missing.npy"], "No such file"),
        (["--mask-file", "missing.npy", "--size", "64"], "cannot be combined"),
        (["--fft-workers", "0"], "at least 1"),
        (["--na", "1.6"], "medium_index"),
        (["--focus-nm", "nan"], "finite"),
        (["--size", "128"], "fewer than two periods"),
        (["--size", "512", "--feature-width-nm", "600"], "below the 512 nm field"),
        (["--size", "4096"], "--max-memory-gib"),
        (["--size", "100000"], "--max-memory-gib"),
        (["--preview"], "requires --output-dir"),
        (["--mask", "isolated-line", "--pitch-nm", "99"], "does not apply"),
        (["--self-test", "--describe-environment"], "not allowed with"),
    ],
)
def test_errors(arguments, message):
    result = run(*arguments, check=False)
    assert result.returncode == 2
    assert message in result.stderr
    assert "Traceback" not in result.stderr


def test_rejects_pickled_mask(tmp_path):
    path = tmp_path / "mask.npy"
    np.save(path, np.array([[{}]], dtype=object))
    result = run("--mask-file", path, check=False)
    assert result.returncode == 2 and "allow_pickle" in result.stderr
