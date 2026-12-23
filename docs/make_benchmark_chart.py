# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib"]
# ///
"""Draw docs/images/benchmark.png, the wheel variants, and
docs/images/benchmark-all.png, the wheel variants with JAX and PyTorch, from
the results in docs/data.

    uv run --python 3.13 docs/make_benchmark_chart.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parent
INK, MUTED, LIGHT_GRAY, BLUE, VIOLET = "#191919", "#666666", "#cdcdcd", "#257de0", "#6c4ee0"
GREEN, LIGHT_GREEN, ORANGE, LIGHT_ORANGE = "#0f9d76", "#7ccdb5", "#e4502b", "#f29f86"

plt.rcParams.update({
    "figure.dpi": 110, "figure.facecolor": "white", "savefig.bbox": "tight", "savefig.dpi": 200,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "legend.frameon": False,
})


def variants() -> None:
    """PyPI, the shared OpenBLAS and the shared MKL wheels, from the run which has all three."""
    recorded = json.loads((DOCS / "data" / "benchmark.json").read_text())
    cases = recorded["mkl_session"]["cases"]
    sets = [("pypi", "PyPI wheels", LIGHT_GRAY), ("shared", "Shared OpenBLAS", BLUE),
            ("mkl", "Shared MKL", VIOLET)]
    right = max(c["total"]["pypi"] for c in cases) * 1.38

    fig, ax = plt.subplots(figsize=(9, 4.6))
    gap, height, step = 1.55, 0.26, 0.31  # between cases, bar height, between bars
    for row, case in enumerate(cases):
        y = gap * row
        pypi = case["total"]["pypi"]
        for i, (key, label, colour) in enumerate(sets):
            value = case["total"][key]
            ax.barh(y + i * step, value, height=height, color=colour, label=label if row == 0 else None)
            ax.annotate(f"{value:,} ms", (value, y + i * step), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=MUTED if key == "pypi" else INK)
            if key != "pypi":
                ax.annotate(f"{pypi / value:.1f}×", (right - 50, y + i * step), ha="right", va="center",
                            fontsize=15, fontweight="bold", color=colour)
        ax.annotate(case["name"], (0, y - 0.28), va="bottom", fontsize=10)
    ax.annotate("against PyPI", (right - 50, -0.5), ha="right", va="bottom", fontsize=9, color=MUTED)
    ax.set(xlim=(0, right), ylim=(gap * (len(cases) - 1) + 2 * step + 0.4, -0.8), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, handlelength=1,
              handleheight=0.9, borderaxespad=0)
    target = DOCS / "images" / "benchmark.png"
    fig.savefig(target)
    print(f"wrote {target}")


# The environment whose scipy sweep the JAX and PyTorch pages compare with.
# For JAX it is the GPU one: scipy was slower in the process that ran JAX on
# the CPU, so this gives the lower speedups.
SWEEP_BASELINE = {"JAX": "cuda13", "PyTorch": "cpu"}


def load(name: str) -> dict:
    return json.loads((DOCS / "data" / name).read_text())


def cases() -> list[tuple[str, dict[str, tuple[float, float]]]]:
    """Each case maps a set of wheels to (time in ms, time of PyPI's numpy and scipy).

    The wheel variants come from the run which has all three sets. JAX and
    PyTorch ran in other sessions, so each is compared with the scipy time of
    its own session, as on their pages: per image from the CPU environment, and
    for the sweep from the environment the page names in SWEEP_BASELINE. "One
    image" is step 3 only at 1024 px: the warm case of the variant benchmark and
    the per-image benchmark of JAX and PyTorch.
    """
    variant = {c["name"]: c["total"] for c in load("benchmark.json")["mkl_session"]["cases"]}
    jax, torch = load("jax-benchmark.json"), load("torch-benchmark.json")

    def image(data, key, env):
        rows = {r["environment"]: r for r in data["per_image"]["results"] if r["size"] == 1024}
        return rows[env][key], rows["cpu"]["scipy"]

    def sweep(data, label, env):
        rows = {(r["environment"], r["pipeline"]): r["sweep"] for r in data["focus_sweep"]["results"]}
        baseline = rows[SWEEP_BASELINE[label], "SciPy modes, SciPy propagation"]
        return rows[env, f"{label} modes, {label} propagation"], baseline

    result = []
    for title, name, measured in [
        ("Focus sweep, 16 × 512 px", "Focus sweep, 16 × 512 px, cold",
         lambda data, key, label, env: sweep(data, label, env)),
        ("One image, 1024 px, step 3 only", "One image, 1024 px, warm",
         lambda data, key, label, env: image(data, key, env)),
    ]:
        total = variant[name]
        result.append((title, {
            "pypi": (total["pypi"], total["pypi"]),
            "shared": (total["shared"], total["pypi"]),
            "mkl": (total["mkl"], total["pypi"]),
            "jax_cpu": measured(jax, "jax", "JAX", "cpu"),
            "torch_cpu": measured(torch, "torch", "PyTorch", "cpu"),
            "jax_gpu": measured(jax, "jax", "JAX", "cuda13"),
            "torch_gpu": measured(torch, "torch", "PyTorch", "cu134"),
        }))
    return result


def everything() -> None:
    """numpy and scipy from PyPI, the shared OpenBLAS and MKL variants, JAX and PyTorch."""
    sets = [("pypi", "PyPI wheels", LIGHT_GRAY), ("shared", "Shared OpenBLAS", BLUE),
            ("mkl", "Shared MKL", VIOLET), ("jax_cpu", "JAX, CPU", LIGHT_GREEN),
            ("torch_cpu", "PyTorch, CPU", LIGHT_ORANGE), ("jax_gpu", "JAX, RTX 2060", GREEN),
            ("torch_gpu", "PyTorch, RTX 2060", ORANGE)]
    rows = cases()
    right = max(times["pypi"][0] for _, times in rows) * 1.38

    fig, ax = plt.subplots(figsize=(9, 6.4))
    gap, height, step = 2.75, 0.26, 0.31  # between cases, bar height, between bars
    for row, (title, times) in enumerate(rows):
        y = gap * row
        full = rows[0][1]["pypi"][0]  # PyPI fills the same width in each case
        for i, (key, label, colour) in enumerate(sets):
            value, pypi = times[key]
            text = f"{value:,.0f} ms" if value >= 100 else f"{value:.1f} ms"
            width = full * value / pypi  # so the length matches the speedup
            ax.barh(y + i * step, width, height=height, color=colour, label=label if row == 0 else None)
            ax.annotate(text, (width, y + i * step), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=9, color=MUTED if key == "pypi" else INK)
            if key != "pypi":
                ax.annotate(f"{pypi / value:.1f}×", (right - 50, y + i * step), ha="right", va="center",
                            fontsize=15, fontweight="bold", color=colour)
        ax.annotate(title, (0, y - 0.28), va="bottom", fontsize=10)
    ax.annotate("against PyPI", (right - 50, -0.5), ha="right", va="bottom", fontsize=9, color=MUTED)
    ax.set(xlim=(0, right), ylim=(gap * (len(rows) - 1) + (len(sets) - 1) * step + 0.4, -0.8),
           xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=4, handlelength=1,
              handleheight=0.9, borderaxespad=0)
    target = DOCS / "images" / "benchmark-all.png"
    fig.savefig(target)
    print(f"wrote {target}")


def main() -> None:
    variants()
    everything()


if __name__ == "__main__":
    main()
