"""Synthetic smoke-test data in the extractor's materialized format: python smoke_data.py OUT."""
import json, random, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
out = Path(sys.argv[1]); rnd = random.Random(0)
WORDS = "the council met last night bonds amount to sum voted ½ mile § 3 æsthetic Wholesale".split()
font = ImageFont.load_default(size=26)
for split in ("train", "val"):
    d = out / split / "det" / "images"; d.mkdir(parents=True, exist_ok=True); labels = {}
    for t in range(6):
        W = H = 512 if t % 2 else 700      # some tiles smaller than --size: padded
        im = Image.new("RGB", (W, H), (236, 228, 210)); dr = ImageDraw.Draw(im); polys, ign = [], []
        y = 10
        while y < H - 40:
            x = 10
            while x < W - 120:
                w = rnd.choice(WORDS); b = dr.textbbox((x, y), w, font=font); dr.text((x, y), w, fill=(30, 25, 20), font=font)
                q = [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]
                (ign if rnd.random() < 0.15 else polys).append(q); x = b[2] + 14
            y += 40
        name = f"{split}{t}.jpg"; im.save(d / name)
        labels[name] = dict(img_dimensions=[W, H], img_hash="", polygons=dict(words=polys, ignore=ign))
    (out / split / "det" / "labels.json").write_text(json.dumps(labels))
    d = out / split / "rec" / "images"; d.mkdir(parents=True, exist_ok=True); labels = {}
    for i in range(40):
        w = rnd.choice(WORDS); im = Image.new("RGB", (220, 50), (236, 228, 210)); dr = ImageDraw.Draw(im)
        dr.text((12, 8), w, fill=(30, 25, 20), font=font); b = dr.textbbox((12, 8), w, font=font)
        name = f"{split}{i}.jpg"; im.save(d / name)
        labels[name] = dict(text=w, box=list(b), src="anchor") if i % 2 else w
    (out / split / "rec" / "labels.json").write_text(json.dumps(labels, ensure_ascii=False))
