# /// script
# requires-python = ">=3.12"
# dependencies = ["pillow"]
# ///
"""Write site/preview.png, the image shown when a page of the site is linked.

It is the picture at the top of index.html at link-preview size: the contact
hole mask on the left and its aerial image on the right, from site/data.js.

    uv run --python 3.13 site/make_preview.py
"""

import base64
import json
from pathlib import Path

from PIL import Image, ImageDraw

SITE = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1200, 630
TILE = HEIGHT // 2  # one 512 nm field; the pattern repeats, so tiles join up
# The colour scale of the aerial images in index.html
STOPS = ["#050b14", "#0e3d7e", "#257de0", "#9dc8f7", "#ffffff"]
AMBER = (224, 165, 38)


def colour(value: int) -> tuple[int, int, int]:
    t = value / 255 * (len(STOPS) - 1)
    i = min(int(t), len(STOPS) - 2)
    f = t - i
    low, high = (tuple(int(s[k:k + 2], 16) for k in (1, 3, 5)) for s in STOPS[i:i + 2])
    return tuple(round(a + (b - a) * f) for a, b in zip(low, high))


def tiled(b64: str, side: int, gray: bool) -> Image.Image:
    values = base64.b64decode(b64)
    small = Image.new("RGB", (side, side))
    small.putdata([(v, v, v) if gray else colour(v) for v in values])
    tile = small.resize((TILE, TILE), Image.NEAREST if gray else Image.BICUBIC)
    out = Image.new("RGB", (WIDTH, HEIGHT))
    for x in range(0, WIDTH, TILE):
        for y in range(0, HEIGHT, TILE):
            out.paste(tile, (x, y))
    return out


def main() -> None:
    text = (SITE / "data.js").read_text()
    demo = json.loads(text[text.index("{"):text.rindex("}") + 1])
    contacts, side = demo["masks"]["contacts"], demo["side"]
    image = tiled(contacts["frames"][0], side, gray=False)
    mask = tiled(contacts["mask"], side, gray=True)

    # The mask on the left of a diagonal, as in the picture at the top of index.html
    top, bottom = WIDTH * 0.56, WIDTH * 0.44
    clip = Image.new("L", (WIDTH, HEIGHT))
    ImageDraw.Draw(clip).polygon([(0, 0), (top, 0), (bottom, HEIGHT), (0, HEIGHT)], fill=255)
    image.paste(mask, mask=clip)
    ImageDraw.Draw(image).line([(top, 0), (bottom, HEIGHT)], fill=AMBER, width=5)

    target = SITE / "preview.png"
    image.save(target, optimize=True)
    print(f"wrote {target} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
