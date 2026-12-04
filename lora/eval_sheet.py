"""Grid of eval images: one row per (prompt, seed), one column per epoch.
Usage: python eval_sheet.py <eval dir> <epoch stem> [...]"""
import glob, os, sys
from PIL import Image, ImageDraw

d, stems = sys.argv[1], sys.argv[2:]
T = 220
rows = sorted({tuple(os.path.basename(f).split("--")[1].rsplit("-s", 1)) for f in glob.glob(f"{d}/*--*.png")})
sheet = Image.new("RGB", (len(stems) * T + 110, len(rows) * T + 20), (40, 40, 40))
dr = ImageDraw.Draw(sheet)
for c, s in enumerate(stems):
    dr.text((110 + c * T + 4, 4), s.replace("praxicon-", ""), fill=(255, 255, 255))
for r, (k, seed) in enumerate(rows):
    dr.text((4, 20 + r * T + T // 2), k, fill=(255, 255, 255))
    for c, s in enumerate(stems):
        f = f"{d}/{s}--{k}-s{seed}"
        if os.path.exists(f):
            sheet.paste(Image.open(f).resize((T, T)), (110 + c * T, 20 + r * T))
sheet.save(f"{d}/_grid.png")
print(f"{d}/_grid.png")
