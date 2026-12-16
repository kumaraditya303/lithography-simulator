# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = ["numpy==2.5.4", "scipy==1.18.1"]
#
# [tool.uv]
# preview-features = ["wheel-variants"]
#
# [[tool.uv.index]]
# name = "wheelnext-variants"
# url = "https://wheelnext.github.io/variants-index/v0.2.0/"
# explicit = true
#
# [tool.uv.sources]
# numpy = { index = "wheelnext-variants" }
# scipy = { index = "wheelnext-variants" }
# ///
"""Run ../lithography.py with experimental NumPy and SciPy wheel variants.

Only the inline metadata differs from the ordinary script. Being a separate
file, it also gets a script environment of its own; see docs/uv-feedback.md.
"""

from pathlib import Path
import runpy
import sys

script = Path(__file__).resolve().parent.parent / "lithography.py"
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name="__main__")
