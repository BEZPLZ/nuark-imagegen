r"""Burned ground, SPEC-region-ground.md slice C3 (2026-12-05): finalists at the game camera, for the user's pick.

Round 1 (sets burned-ash, burned-char) all came out as cracked dry mud, so round 2 (burned-soot,
burned-cinder) named soot, cinders and charred bits and put mud cracks in the negative prompt.
The finalists from round 2 are shown at a 4 m repeat (scree's) beside today's rubble earth, which
the company town uses now. They are already at contrast 25-28, the top of the game's range,
so only two are also shown quietened to x0.7 about their mean (as concrete_quiet.py and
scree_quiet.py do).

    venv\Scripts\python.exe ground\burned_preview.py

Writes runs/ground/burned-preview/<name>/colour.png for the quietened ones and burned-game-view.png.
The user picked B (s4305) at 4 m, "maybe warm it": --warm shows it warmed half and fully toward
rubble earth's hue at the same brightness (burned-warm-view.png).
"""
import os, sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import groundlib as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "runs", "ground")
HERE = os.path.join(R, "burned-preview")
RUBBLE = "Q:/claude/nuark/Assets/Art/Materials/SandhavenRubbleEarth.png"


def load(p):
    return np.asarray(Image.open(p).convert("RGB").resize((1024, 1024), Image.LANCZOS)).astype(np.float32)


def quiet(a, k):
    m = a.reshape(-1, 3).mean(0)
    return np.clip(m + (a - m) * k, 0, 255)


def contrast(a):
    return float((a @ np.array([0.299, 0.587, 0.114], dtype=np.float32)).std())


def cand(s):
    return load(os.path.join(R, s, "colour.png"))


views = [(load(RUBBLE), 3.0, "0  today: rubble earth, 3 m (company town)")]
for i, s in enumerate(["burned-cinder/s4301", "burned-cinder/s4305", "burned-cinder/s4307",
                       "burned-cinder/s4306", "burned-soot/s4206", "burned-soot/s4203"]):
    views.append((cand(s), 4.0, f"{chr(65 + i)}  {s.split('/')[1]} ({s.split('/')[0][7:]}), 4 m"))
for letter, s in (("B", "burned-cinder/s4305"), ("E", "burned-soot/s4206")):
    a = quiet(cand(s), 0.7)
    d = os.path.join(HERE, f"{letter}-{s.split('/')[1]}-x0.7"); os.makedirs(d, exist_ok=True)
    Image.fromarray(a.round().astype(np.uint8)).save(os.path.join(d, "colour.png"))
    views.append((a, 4.0, f"{letter}q {s.split('/')[1]} x0.7, 4 m"))



def warm(a, k):
    """Move the mean colour's hue k of the way toward rubble earth's (R/G, B/G), same brightness."""
    m = a.reshape(-1, 3).mean(0); t = load(RUBBLE).reshape(-1, 3).mean(0)
    want = np.array([m[0] / m[1] + k * (t[0] / t[1] - m[0] / m[1]), 1.0, m[2] / m[1] + k * (t[2] / t[1] - m[2] / m[1])])
    gain = want * m[1] / m
    w = np.array([0.299, 0.587, 0.114]); gain *= (w @ m) / (w @ (m * gain))
    return np.clip(a * gain, 0, 255)


if "--warm" in sys.argv:
    b = cand("burned-cinder/s4305")
    views = [(load(RUBBLE), 3.0, "0  today: rubble earth, 3 m"), (b, 4.0, "B  s4305 as made, 4 m")]
    for name, k in (("W1-s4305-warm0.5", 0.5), ("W2-s4305-warm1.0", 1.0)):
        a = warm(b, k)
        d = os.path.join(HERE, name); os.makedirs(d, exist_ok=True)
        Image.fromarray(a.round().astype(np.uint8)).save(os.path.join(d, "colour.png"))
        views.append((a, 4.0, f"{name[:2]}  s4305 warmed {k:.1f} toward rubble earth's hue, 4 m"))

W, H, C = 640, 360, 2 if "--warm" in sys.argv else 3
rows = (len(views) + C - 1) // C
sheet = Image.new("RGB", (C * (W + 10) + 10, rows * (H + 26) + 10), (20, 18, 15)); dr = ImageDraw.Draw(sheet)
for i, (a, repeat, label) in enumerate(views):
    v = g.game_view(a.round() / 255.0, repeat, width=W, height=H, ss=2)
    mean = tuple(int(c) for c in a.reshape(-1, 3).mean(0).round())
    x, y = 10 + (i % C) * (W + 10), 10 + (i // C) * (H + 26)
    sheet.paste(v.resize((W, H)), (x, y))
    dr.text((x, y + H + 6), f"{label}   contrast {contrast(a):.0f}   mean {mean}", fill=(235, 225, 205))
os.makedirs(HERE, exist_ok=True)
sheet.save(os.path.join(HERE, "burned-warm-view.png" if "--warm" in sys.argv else "burned-game-view.png"))
print("ok")
