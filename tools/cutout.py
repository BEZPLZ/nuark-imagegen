"""Cut the background off generated icons and build a review sheet.

Usage (run with the venv python):
  venv/Scripts/python.exe tools/cutout.py OUT_DIR IMAGE [IMAGE ...] [--compare MASTER.png ...]

For each IMAGE writes OUT_DIR/<name>-cut.png (transparent, trimmed, square, small margin)
and OUT_DIR/_review.png: every icon at 128 px, 42 px on #151314 (item slot) and
25 px on #3F3931 (skill plate), with any --compare masters in the first rows.
"""
import argparse, os
from PIL import Image, ImageDraw
from rembg import new_session, remove

ROW_BG = (40, 40, 40)
SIZES = [(128, (40, 40, 40)), (42, (0x15, 0x13, 0x14)), (25, (0x3F, 0x39, 0x31))]


def square_trim(im, margin=0.06):
    box = im.getchannel("A").point(lambda a: 255 if a > 16 else 0).getbbox()
    im = im.crop(box)
    side = int(max(im.size) * (1 + 2 * margin))
    out = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    out.alpha_composite(im, ((side - im.width) // 2, (side - im.height) // 2))
    return out


def tile(im):
    w = sum(s for s, _ in SIZES) + 10 * (len(SIZES) + 1)
    t = Image.new("RGB", (w, 128 + 20), ROW_BG)
    x = 10
    for s, bg in SIZES:
        plate = Image.new("RGBA", (s, s), bg + (255,))
        plate.alpha_composite(im.resize((s, s), Image.LANCZOS))
        t.paste(plate.convert("RGB"), (x, 10 + (128 - s) // 2))
        x += s + 10
    return t


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("images", nargs="+")
    p.add_argument("--compare", nargs="*", default=[])
    p.add_argument("--model", default="birefnet-general")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sess = new_session(a.model)
    rows = []
    for m in a.compare:
        rows.append(("master: " + os.path.basename(m), square_trim(Image.open(m).convert("RGBA"))))
    for f in a.images:
        cut = square_trim(remove(Image.open(f).convert("RGB"), session=sess).convert("RGBA"))
        dst = os.path.join(a.out, os.path.splitext(os.path.basename(f))[0] + "-cut.png")
        cut.save(dst)
        print(dst)
        rows.append((os.path.basename(f), cut))
    tiles = [(n, tile(im)) for n, im in rows]
    W = max(t.width for _, t in tiles) + 260
    sheet = Image.new("RGB", (W, len(tiles) * 150), ROW_BG)
    d = ImageDraw.Draw(sheet)
    for i, (n, t) in enumerate(tiles):
        sheet.paste(t, (0, i * 150))
        d.text((t.width + 10, i * 150 + 65), n, fill=(230, 230, 230))
    sheet.save(os.path.join(a.out, "_review.png"))


if __name__ == "__main__":
    main()
