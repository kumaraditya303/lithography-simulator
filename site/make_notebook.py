# /// script
# requires-python = ">=3.12"
# dependencies = ["nbconvert", "ipython"]
# ///
"""Write site/notebook.html: notebooks/lithography.ipynb rendered with its output.

Links to other files of the repository point to GitHub, so the page also works
outside the repository.

    uv run --python 3.13 site/make_notebook.py
"""

from pathlib import Path

import nbformat
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parent.parent
REPOSITORY = "https://github.com/kumaraditya303/lithography-simulator/blob/main/"


def main() -> None:
    notebook = nbformat.read(ROOT / "notebooks" / "lithography.ipynb", as_version=4)
    html, _ = HTMLExporter().from_notebook_node(notebook)
    html = html.replace('href="../', f'href="{REPOSITORY}')
    html = html.replace(
        "<title>Notebook</title>",
        '<title>Computational lithography, step by step</title>\n'
        '<link rel="icon" href="favicon.svg" type="image/svg+xml">',
    )
    target = Path(__file__).with_name("notebook.html")
    target.write_text(html)
    print(f"wrote {target} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
