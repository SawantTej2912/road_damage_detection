"""Make the README hero image: the selected model's predictions on four held-out test images.

Reads the four images straight out of the official RDD2022 Figshare archive with HTTP range
requests (a few MB instead of the 13 GB download), then draws the selected YOLO11n @800
predictions. Needs the selected checkpoint under results/ (not committed).

    python scripts/make_readme_hero.py
"""
from __future__ import annotations

import csv
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.constants import OFFICIAL_MIRROR_URL  # noqa: E402

CKPT = ROOT / "results/week5_official_outputs/yolo11n_800/seed_0/train/weights/best.pt"
OUT = ROOT / "figures/readme/predictions_hero.jpg"
PICKS = [  # test-split image ids, chosen for a mix of countries and damage types
    ("China_MotorBike/China_MotorBike_000641", "China (motorbike)"),
    ("Japan/Japan_000639", "Japan"),
    ("India/India_003362", "India"),
    ("Czech/Czech_002262", "Czech Republic"),
]
NAMES = {0: "long. crack", 1: "trans. crack", 2: "alligator", 3: "pothole"}
COLORS = {0: (37, 99, 235), 1: (8, 145, 178), 2: (234, 88, 12), 3: (219, 39, 119)}
CONF, TILE, GAP = 0.25, 640, 8


class HttpRangeFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = int(self._get(0, 0)[1].split("/")[-1])

    def _get(self, start, end):
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={start}-{end}"})
        with urllib.request.urlopen(req, timeout=60) as r:  # follows the fresh signed redirect
            return r.read(), r.headers["Content-Range"]

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        data, _ = self._get(self.pos, self.pos + n - 1)
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b)); b[: len(d)] = d; return len(d)


class View(io.RawIOBase):
    """Window [offset, offset+length) of an underlying seekable file."""
    def __init__(self, f, offset, length):
        self.f, self.off, self.len, self.pos = f, offset, length, 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = {0: o, 1: self.pos + o, 2: self.len + o}[w]; return self.pos
    def read(self, n=-1):
        if n is None or n < 0: n = self.len - self.pos
        n = min(n, self.len - self.pos)
        if n <= 0: return b""
        self.f.seek(self.off + self.pos); d = self.f.read(n); self.pos += len(d); return d
    def readinto(self, b):
        d = self.read(len(b)); b[: len(d)] = d; return len(d)


def data_offset(raw, info):
    raw.seek(info.header_offset)
    h = raw.read(30)
    return info.header_offset + 30 + int.from_bytes(h[26:28], "little") + int.from_bytes(h[28:30], "little")


def fetch(ids: list[str]) -> dict[str, Image.Image]:
    rows = {r["image_id"]: r for r in csv.DictReader(open(ROOT / "data/splits/test.csv"))}
    raw = HttpRangeFile(OFFICIAL_MIRROR_URL)
    outer = zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 16))
    inner_info = {Path(i.filename).stem: i for i in outer.infolist() if i.filename.endswith(".zip")}
    images = {}
    for image_id in ids:
        row = rows[image_id]
        info = inner_info[row["country"]]  # inner country zips are stored, not compressed
        inner = zipfile.ZipFile(io.BufferedReader(View(raw, data_offset(raw, info), info.compress_size), 1 << 16))
        name = next(n for n in inner.namelist() if n.endswith(Path(row["source_image"]).name))
        images[image_id] = Image.open(io.BytesIO(inner.read(name))).convert("RGB")
        print("fetched", image_id, flush=True)
    return images


def render_tile(model, src: Image.Image, label: str, font_box, font_label) -> Image.Image:
    r = model.predict(src, imgsz=800, conf=CONF, verbose=False)[0]
    sc = TILE / max(src.size)
    im = src.resize((round(src.width * sc), round(src.height * sc)), Image.LANCZOS)
    tile = Image.new("RGB", (TILE, TILE), (20, 20, 20))
    ox, oy = (TILE - im.width) // 2, (TILE - im.height) // 2
    tile.paste(im, (ox, oy))
    d = ImageDraw.Draw(tile)
    for (x1, y1, x2, y2), c, p in zip(r.boxes.xyxy.tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist()):
        x1, x2, y1, y2 = x1 * sc + ox, x2 * sc + ox, y1 * sc + oy, y2 * sc + oy
        d.rectangle([x1, y1, x2, y2], outline=COLORS[c], width=3)
        text = f"{NAMES[c]} {p:.2f}"
        ty = y1 - 24 if y1 - 24 > oy else y1
        d.rectangle([x1, ty, x1 + d.textlength(text, font=font_box) + 10, ty + 22], fill=COLORS[c])
        d.text((x1 + 5, ty + 2), text, font=font_box, fill="white")
    w = d.textlength(label, font=font_label)
    d.rounded_rectangle([12, TILE - 48, 12 + w + 22, TILE - 12], radius=8, fill=(0, 0, 0))
    d.text((23, TILE - 44), label, font=font_label, fill="white")
    return tile


def main() -> None:
    from ultralytics import YOLO

    def font(size):
        try:
            return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", size)
        except OSError:
            return ImageFont.truetype("DejaVuSans-Bold.ttf", size)

    model = YOLO(str(CKPT))
    images = fetch([i for i, _ in PICKS])
    tiles = [render_tile(model, images[i], label, font(17), font(22)) for i, label in PICKS]
    out = Image.new("RGB", (2 * TILE + GAP, 2 * TILE + GAP), "white")
    for k, t in enumerate(tiles):
        out.paste(t, ((k % 2) * (TILE + GAP), (k // 2) * (TILE + GAP)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.save(OUT, quality=85, optimize=True)
    print(OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
