"""Paint chalk-white stone strips into a draft's start picture (round 2, Selenite strip panes).

Usage: paint_stone.py in_cut.png out.png [--top 0.45] [--box x0,y0,x1,y1] [--pitch 0.035] [--angle 0]
The brightest --top share of the object's pixels (inside --box, as fractions of the frame) become chalk stone,
shaded by their own lightness, with thin darker seams every --pitch of the frame, so img2img paints strips
of stone there instead of leather. Round 1 did the same by hand for Limestone 62-64."""
import argparse, math
import numpy as np
from PIL import Image
from scipy import ndimage

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--top", type=float, default=0.45)
ap.add_argument("--box", default="0,0,1,1")
ap.add_argument("--pitch", type=float, default=0.035)
ap.add_argument("--angle", type=float, default=0.0, help="seam direction in degrees from vertical")
a = ap.parse_args()

im = np.asarray(Image.open(a.src).convert("RGBA")).astype(float)
h, w = im.shape[:2]
rgb, alpha = im[..., :3], im[..., 3]
lum = rgb @ [0.299, 0.587, 0.114]
x0, y0, x1, y1 = (float(v) for v in a.box.split(","))
yy, xx = np.mgrid[0:h, 0:w]
inbox = (xx >= x0 * w) & (xx < x1 * w) & (yy >= y0 * h) & (yy < y1 * h)
obj = (alpha > 200) & inbox
thr = np.quantile(lum[obj], 1 - a.top)
mask = obj & (lum >= thr)
mask = ndimage.binary_opening(mask, iterations=2)
mask = ndimage.binary_closing(mask, iterations=4)
mask = ndimage.binary_fill_holes(mask) & (alpha > 200)
# chalk: warm white, shading kept from the source lightness
shade = np.clip((lum - lum[mask].min()) / (np.ptp(lum[mask]) + 1e-6), 0, 1)
chalk = np.stack([200 + 50 * shade, 196 + 50 * shade, 186 + 50 * shade], -1)
# seams: thin darker lines across the plates
t = math.radians(a.angle)
coord = xx * math.cos(t) + yy * math.sin(t)
seam = (np.mod(coord, a.pitch * w) < max(2, a.pitch * w * 0.12))
chalk[seam] *= 0.62
soft = ndimage.gaussian_filter(mask.astype(float), 1.5)[..., None]
out = rgb * (1 - soft) + chalk * soft
res = np.dstack([out, alpha]).clip(0, 255).astype(np.uint8)
Image.fromarray(res, "RGBA").save(a.out)
print(a.out, f"stone share {mask.sum() / max(1, (alpha > 200).sum()):.2f}")
