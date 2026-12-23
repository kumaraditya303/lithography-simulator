"""Tests of the target file written by capture_target.py."""

import argparse
from pathlib import Path
import sys
import tomllib
from types import ModuleType, SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import capture_target


def fake_providers(monkeypatch, **configs):
    """Install provider modules which report the given features."""
    for namespace, name in (
        ("x86_64", "X8664Plugin"),
        ("aarch64", "AArch64Plugin"),
        ("nvidia", "NvidiaVariantPlugin"),
    ):
        features = [
            SimpleNamespace(name=feature, values=values)
            for feature, values in configs.get(namespace, {}).items()
        ]
        package = f"{namespace}_variant_provider"
        module = ModuleType(f"{package}.plugin")
        plugin = SimpleNamespace(get_supported_configs=lambda f=features: f)
        setattr(module, name, plugin)
        monkeypatch.setitem(sys.modules, package, ModuleType(package))
        monkeypatch.setitem(sys.modules, f"{package}.plugin", module)


def capture(monkeypatch, capsys, *args, system="Linux"):
    monkeypatch.setattr(sys, "argv", ["capture_target.py", *args])
    monkeypatch.setattr(capture_target.platform, "system", lambda: system)
    capture_target.main()
    return tomllib.loads(capsys.readouterr().out)


def test_x86_host_with_gpu(monkeypatch, capsys):
    nvidia = {
        "cuda_version_lower_bound": ["13.0", "13", "12.9"],
        "sm_arch": ["75_real", "70_real", "70_virtual"],
    }
    level = {"level": ["v4", "v3", "v2", "v1"]}
    fake_providers(monkeypatch, x86_64=level, nvidia=nvidia)
    assert capture(monkeypatch, capsys) == {
        "x86_64": level,
        "nvidia": nvidia,
        "blas_lapack": {"provider": ["openblas64", "openblas"]},
    }


def test_arm_mac_is_capped(monkeypatch, capsys):
    fake_providers(monkeypatch, aarch64={"version": ["9.0a", "8.6a", "8.4a", "8a"]})
    assert capture(monkeypatch, capsys, system="Darwin") == {
        "aarch64": {"version": ["8.4a", "8a"]},
        "blas_lapack": {"provider": ["accelerate", "openblas64", "openblas"]},
    }


def test_blas_option_replaces_the_list(monkeypatch, capsys):
    fake_providers(monkeypatch)
    assert capture(monkeypatch, capsys, "--blas", "mkl, openblas") == {
        "blas_lapack": {"provider": ["mkl", "openblas"]}
    }


@pytest.mark.parametrize("text", ["", "mkl,", 'mk"l'])
def test_bad_blas_list(text):
    with pytest.raises(argparse.ArgumentTypeError):
        capture_target.blas_list(text)
