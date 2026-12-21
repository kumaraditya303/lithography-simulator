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
INK, MUTED, LIGHT_GRAY, BLUE = "#191919", "#666666", "#cdcdcd", "#257de0"

plt.rcParams.update({
    "figure.dpi": 110, "figure.facecolor": "white", "savefig.bbox": "tight", "savefig.dpi": 200,
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK, "legend.frameon": False,
})


def main() -> None:
    recorded = json.loads((DOCS / "data" / "benchmark.json").read_text())
    cases = recorded["cases"]

    fig, ax = plt.subplots(figsize=(9, 4))
    gap = 1.35  # vertical distance between cases
    for row, case in enumerate(cases):
        y = gap * row
        pypi, shared = case["total"]["pypi"], case["total"]["shared"]
        ax.barh(y, pypi, height=0.3, color=LIGHT_GRAY, label="PyPI wheels" if row == 0 else None)
        ax.barh(y + 0.36, shared, height=0.3, color=BLUE,
                label="numpy and scipy sharing one OpenBLAS" if row == 0 else None)
        ax.annotate(f"{pypi:,} ms", (pypi, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9, color=MUTED)
        ax.annotate(f"{shared:,} ms", (shared, y + 0.36), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=9)
        ax.annotate(f"{pypi / shared:.1f}×", (4600, y + 0.18), ha="right", va="center",
                    fontsize=18, fontweight="bold")
        ax.annotate(case["name"], (0, y - 0.3), va="bottom", fontsize=10)
    sweep = cases[0]
    eigensolve = sweep["steps"]["eigensolve"]
    ax.annotate(f"eigensolves alone: {eigensolve['pypi']:,} → {eigensolve['shared']} ms",
                (sweep["total"]["shared"], 0.36), xytext=(62, 0), textcoords="offset points",
                va="center", fontsize=9, color=MUTED, fontfamily="DejaVu Sans")
    ax.annotate("faster", (4600, -0.45), ha="right", va="bottom", fontsize=9, color=MUTED)
    ax.set(xlim=(0, 4650), ylim=(gap * (len(cases) - 1) + 0.6, -0.75), xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=2, handlelength=1,
              handleheight=0.9, borderaxespad=0)
    target = DOCS / "images" / "benchmark.png"
    fig.savefig(target)
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
