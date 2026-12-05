r"""Scree, SPEC-region-ground.md RG3 / slice C2 (2026-12-04): s2006 quietened, for the user's pick.

s2006 (picked in the ground-textures trial) has a contrast of 51 against 11-27 for every ground
surface in Prax, so it is scaled about its own mean like the broken concrete (concrete_quiet.py):
same pattern, same mean colour, x0.5 or x0.35 the contrast. Shown at the game camera at 3 m (the
repeat of rubble earth and hardpan) and 4 m, beside today's rubble earth, which the Scree Line
and the High Route use now.

    venv\Scripts\python.exe ground\scree_quiet.py

Contrast here is the standard deviation of brightness (0.299 R + 0.587 G + 0.114 B, 0-255) at
1024 px, the measure in SPEC-region-ground.md's table. Writes
runs/ground/scree-quiet/<name>/colour.png and scree-game-view.png.
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import groundlib as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "runs", "ground")
HERE = os.path.join(R, "scree-quiet")
SCREE = os.path.join(R, "scree", "s2006", "colour.png")
RUBBLE = "Q:/claude/nuark/Assets/Art/Materials/SandhavenRubbleEarth.png"


def load(p):
    return np.asarray(Image.open(p).convert("RGB").resize((1024, 1024), Image.LANCZOS)).astype(np.float32)


def quiet(a, k):
    """Scale every pixel's distance from the mean colour by k: same mean, k times the contrast."""
    m = a.reshape(-1, 3).mean(0)
    return np.clip(m + (a - m) * k, 0, 255)


def contrast(a):
    return float((a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).std())


scree, rubble = load(SCREE), load(RUBBLE)
picks = {"A-scree-x0.5": quiet(scree, 0.5), "B-scree-x0.35": quiet(scree, 0.35)}
for name, a in picks.items():
    d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True)
    Image.fromarray(a.round().astype(np.uint8)).save(os.path.join(d, "colour.png"))

views = [
    (rubble, 3.0, "0  today: rubble earth, 3 m (Scree Line, High Route)"),
    (scree, 3.0, "1  scree s2006 as made, 3 m"),
    (picks["A-scree-x0.5"], 3.0, "A  scree x0.5, 3 m"),
    (picks["B-scree-x0.35"], 3.0, "B  scree x0.35, 3 m"),
    (picks["A-scree-x0.5"], 4.0, "A  scree x0.5, 4 m"),
    (picks["B-scree-x0.35"], 4.0, "B  scree x0.35, 4 m"),
]
W, H = 640, 360
sheet = Image.new("RGB", (2 * W + 30, 3 * (H + 26) + 10), (20, 18, 15)); dr = ImageDraw.Draw(sheet)
for i, (a, repeat, label) in enumerate(views):
    v = g.game_view(a.round() / 255.0, repeat, width=W, height=H, ss=2)
    mean = tuple(int(c) for c in a.reshape(-1, 3).mean(0).round())
    x, y = 10 + (i % 2) * (W + 10), 10 + (i // 2) * (H + 26)
    sheet.paste(v.resize((W, H)), (x, y))
    dr.text((x, y + H + 6), f"{label}   contrast {contrast(a):.0f}   mean {mean}", fill=(235, 225, 205))
sheet.save(os.path.join(HERE, "scree-game-view.png"))
print("ok", {k: round(contrast(v), 1) for k, v in picks.items()})
