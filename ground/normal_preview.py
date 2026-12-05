r"""Normal-map trial, SPEC-region-ground.md RG5 (2026-12-05): how much relief, at the game camera.

Before any shader work: each ground texture lit by Prax's sun (BuildPreviewLighting in SceneGen.cs:
Euler(48, -35, 0), colour (1, 0.91, 0.76) x 1.44, flat ambient (0.56, 0.47, 0.36)) with its
normal map at a few strengths, shown as the change against today's flat normal. The normal comes
from the picture's brightness (groundlib.height_map / normal_map, as the ground tool writes
normal.png), so bright reads as high.

An approximation: Lambert only, no specular, no shadows, no grade or tile blending. It shows how
strong the relief reads and whether it fights the painted shading.

    venv\Scripts\python.exe ground\normal_preview.py

Writes runs/ground/normal-preview/normal-game-view.png.
"""
import math, os, sys
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import groundlib as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.join(ROOT, "runs", "ground", "normal-preview")
M = "Q:/claude/nuark/Assets/Art/Materials/"
SURFACES = [("MountainScree.png", 4.0, "scree"), ("AshenBurnedGround.png", 4.0, "burned ground"),
            ("SandhavenHardpanTrail.png", 3.0, "hardpan"), ("SandhavenBleachedSand.png", 3.0, "bleached sand")]
STRENGTHS = [0.0, 2.0, 4.0, 8.0]

# Light: Unity forward of Euler(48, -35, 0); L points toward the sun. World X = texture column, Z = row
# (as game_view samples: row from +Z, column from +X).
p, y = math.radians(48.0), math.radians(-35.0)
L = -np.array([math.cos(p) * math.sin(y), -math.sin(p), math.cos(p) * math.cos(y)])
SUN = np.array([1.0, 0.91, 0.76]) * 1.44
AMB = np.array([0.56, 0.47, 0.36])


def load(p):
    return np.asarray(Image.open(p).convert("RGB").resize((1024, 1024), Image.LANCZOS)).astype(np.float32) / 255.0


def lit(a, strength):
    h = g.height_map(a).astype(np.float64)
    dx = ndimage.sobel(h, axis=1, mode="wrap") / 8.0
    dz = ndimage.sobel(h, axis=0, mode="wrap") / 8.0
    n = np.stack([-dx * strength, np.ones_like(h), -dz * strength], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    ndl = np.clip(n @ L, 0, None)
    shade = AMB + SUN * ndl[..., None]
    flat = AMB + SUN * L[1]
    return np.clip(a * shade / flat, 0, 1)


W, H = 560, 315
sheet = Image.new("RGB", (len(STRENGTHS) * (W + 10) + 10, len(SURFACES) * (H + 26) + 10), (20, 18, 15))
dr = ImageDraw.Draw(sheet)
for r, (name, repeat, label) in enumerate(SURFACES):
    a = load(M + name)
    for c, s in enumerate(STRENGTHS):
        v = g.game_view(lit(a, s), repeat, width=W, height=H, ss=2)
        x, y0 = 10 + c * (W + 10), 10 + r * (H + 26)
        sheet.paste(v, (x, y0))
        dr.text((x, y0 + H + 6), f"{label}, {repeat:.0f} m   normal strength {s:g}" + ("  (today: flat)" if s == 0 else ""), fill=(235, 225, 205))
os.makedirs(HERE, exist_ok=True)
sheet.save(os.path.join(HERE, "normal-game-view.png"))
print("ok", L.round(3))
