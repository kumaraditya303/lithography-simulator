"""Write site/torch-data.js from docs/data/torch-benchmark.json, for torch.html.

    python3 site/make_torch_data.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    data = json.loads((ROOT / "docs" / "data" / "torch-benchmark.json").read_text())
    target = Path(__file__).with_name("torch-data.js")
    target.write_text(
        "// Written by make_torch_data.py. Do not edit.\n"
        f"const TORCH = {json.dumps(data, ensure_ascii=False, separators=(',', ':'))};\n"
    )
    print(f"wrote {target} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
