r"""Broken concrete, ground-look lever 4 (2026-12-04): the finalists and the user's pick.

The ground tool's three concrete sets (ground/sets.tsv) either kept today's contrast or drifted
into flagstones, so the finalists include today's texture with its contrast scaled down about
its own mean (same mean colour, so MapBaker's 8F8376 tint holds). The user picked
A-today-quiet: today's SandhavenBrokenConcrete.png at 1024 px, contrast x0.6.

    venv\Scripts\python.exe ground\concrete_quiet.py

Needs runs/ground/concrete-{soft,redo,text} from groundgen for B to E. Writes
runs/ground/concrete-quiet/<name>/colour.png and finalists-game-view-2m.png.
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import groundlib as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "runs", "ground")
HERE = os.path.join(R, "concrete-quiet")
TODAY = "Q:/claude/nuark/Assets/Art/Materials/SandhavenBrokenConcrete.png"

def load(p):
    return np.asarray(Image.open(p).convert("RGB").resize((1024, 1024), Image.LANCZOS)).astype(np.float32)

def quiet(a, k):
    """Scale every pixel's distance from the mean colour by k: same mean, k times the contrast."""
    m = a.reshape(-1, 3).mean(0)
    return np.clip(m + (a - m) * k, 0, 255)

finalists = [
    ("0-today", load(TODAY), "today (1254 px, contrast 33)"),
    ("A-today-quiet", quiet(load(TODAY), 0.6), "A  today, contrast x0.6"),
    ("B-soft3005-quiet", quiet(load(f"{R}/concrete-soft/s3005/colour.png"), 0.65), "B  soft s3005, contrast x0.65"),
    ("C-text3205", load(f"{R}/concrete-text/s3205/colour.png"), "C  text s3205 (cracked slabs)"),
    ("D-text3204", load(f"{R}/concrete-text/s3204/colour.png"), "D  text s3204 (pale, quietest)"),
    ("E-redo3105", load(f"{R}/concrete-redo/s3105/colour.png"), "E  redo s3105 (big slabs)"),
]
views = []
for name, a, label in finalists:
    d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True)
    Image.fromarray(a.round().astype(np.uint8)).save(os.path.join(d, "colour.png"))
    v = g.game_view(a.round() / 255.0, 2.0, width=640, height=360, ss=2)
    sd = a.std(axis=(0, 1)).mean(); mean = tuple(int(v) for v in a.reshape(-1, 3).mean(0).round())
    views.append((v, f"{label}   contrast {sd:.0f}   mean {mean}"))
W, H = 640, 360
sheet = Image.new("RGB", (2 * W + 30, 3 * (H + 26) + 10), (20, 18, 15)); dr = ImageDraw.Draw(sheet)
for i, (v, label) in enumerate(views):
    x, y = 10 + (i % 2) * (W + 10), 10 + (i // 2) * (H + 26)
    sheet.paste(v.resize((W, H)), (x, y)); dr.text((x, y + H + 6), label, fill=(235, 225, 205))
sheet.save(os.path.join(HERE, "finalists-game-view-2m.png"))
print("ok")
