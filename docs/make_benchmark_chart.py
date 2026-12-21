# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib"]
# ///
"""Draw docs/images/benchmark.png from docs/data/benchmark.json.

    uv run --python 3.13 docs/make_benchmark_chart.py
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

DOCS = Path(__file__).resolve().parent
INK, MUTED, LIGHT_GRAY, BLUE, VIOLET = "#191919", "#666666", "#cdcdcd", "#257de0", "#6c4ee0"

plt.rcParams.update({
    "figure.dpi": 110, "figure.facecolor": "white", "savefig.bbox": "tight", "savefig.dpi": 200,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "legend.frameon": False,
})


def main() -> None:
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


if __name__ == "__main__":
    main()
