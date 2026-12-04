"""Ground texture checks and maps, without ComfyUI (SPEC-ground-textures.md, slice A).

Pure numpy/scipy/PIL, so it can be tested without a GPU. groundgen.py drives
ComfyUI and calls these. Images are float32 arrays, H x W x 3, values 0..1,
in the file's own (sRGB) encoding unless a function says otherwise.
"""

from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

# GT7 thresholds.
SEAM_MAX = 1.15         # boundary difference at a seam / the largest of the other boundaries
BAND_DETAIL_MIN = 0.8   # fine detail inside the repainted cross / outside it
DELTA_E_MAX = 3.0       # GT6: a retune's average colour vs today's
SEAM_LINE_MAX = 1.3     # fine detail along the old seam line vs elsewhere (a crack painted on it)
BAND_TONE_MAX = 2.0     # average colour inside the repainted cross vs outside it (delta E)


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def load_rgb(path, size: int | None = None) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if size and im.size != (size, size):
        im = im.resize((size, size), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32) / 255.0


def resize_wrap(img: np.ndarray, size: int) -> np.ndarray:
    """Resize a tileable picture so it still tiles: resize a 3x3 repeat, keep the middle."""
    if img.shape[0] == size and img.shape[1] == size:
        return img
    big = to_image(np.tile(img, (3, 3, 1))).resize((size * 3, size * 3), Image.LANCZOS)
    return (np.asarray(big, dtype=np.float32) / 255.0)[size:2 * size, size:2 * size].copy()


def to_image(arr: np.ndarray) -> Image.Image:
    a = np.clip(arr, 0.0, 1.0)
    a = (a * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(a, "L" if a.ndim == 2 else "RGB")


def save(arr: np.ndarray, path) -> None:
    to_image(arr).save(path)


def is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


# ---------------------------------------------------------------------------
# Seams
# ---------------------------------------------------------------------------

def luminance(img: np.ndarray) -> np.ndarray:
    return img[..., 0] * 0.2126 + img[..., 1] * 0.7152 + img[..., 2] * 0.0722


def boundary_diffs(img: np.ndarray, axis: int) -> np.ndarray:
    """d[j] = mean |L(j) - L(j+1)| across boundary j; the last entry is the wrap edge.

    axis=1 compares neighbouring columns (a vertical seam), axis=0 rows."""
    lum = luminance(img) if img.ndim == 3 else img
    diff = np.abs(lum - np.roll(lum, -1, axis=axis))
    return diff.mean(axis=0 if axis == 1 else 1)


def seam_scores(img: np.ndarray) -> dict:
    """How strongly the wrap edge and the centre lines stand out from every other boundary.

    The wrap edge is where a texture meets its own repeat. The centre lines are
    where the original wrap edge sits after the half-shift repair (GT3), so an
    unrepaired seam shows there. Each is divided by the largest of all the other
    boundaries on that axis: a seam is the boundary that stands out from every
    one of them. A median or 99th-percentile reference failed good pictures with
    sharp edges (stones). Calibrated 2026-12-04: the seven accepted Prax ground
    textures and two repaired SDXL candidates score 0.85 to 1.10; an untiled SDXL
    hardpan 1.27, untiled scree 3.6, a known plank seam 1.9. Under 1.0 is ordinary."""
    out = {}
    for name, axis in (("x", 1), ("y", 0)):
        d = boundary_diffs(img, axis)
        n = len(d)
        seams = {"wrap": n - 1, "centre": n // 2 - 1}
        others = np.delete(d, list(seams.values()))
        ref = float(others.max()) or 1e-9
        for key, j in seams.items():
            out[f"{key}_{name}"] = float(d[j] / ref)
    out["worst"] = max(out.values())
    return out


# ---------------------------------------------------------------------------
# Making a texture tile (GT3)
# ---------------------------------------------------------------------------

def cross_weights(h: int, w: int, band: int, feather: int) -> np.ndarray:
    """1 inside a cross through the centre, band px wide, easing to 0 over feather px."""
    def axis_weight(n):
        centre = n / 2.0 - 0.5
        dist = np.abs(np.arange(n) - centre)
        return np.clip((band / 2.0 + feather / 2.0 - dist) / max(feather, 1), 0.0, 1.0)
    wx = axis_weight(w)[None, :]
    wy = axis_weight(h)[:, None]
    return np.maximum(wx, wy).astype(np.float32)


def half_shift(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    return np.roll(img, (h // 2, w // 2), axis=(0, 1))


def patch_weights(h: int, w: int, centres, half: int, feather: int) -> np.ndarray:
    """1 inside squares of side 2*half around each (row, col) centre, easing to 0 over feather px."""
    rows, cols = np.arange(h)[:, None], np.arange(w)[None, :]
    out = np.zeros((h, w), np.float32)
    for r, c in centres:
        dist = np.maximum(np.abs(rows - r), np.abs(cols - c))
        out = np.maximum(out, np.clip((half + feather - dist) / max(feather, 1), 0.0, 1.0))
    return out


def repair(img: np.ndarray, inpaint, band: int = 96, feather: int = 32):
    """Make a picture tile: two inpainting passes. `inpaint(picture, mask)` gets a picture and a
    0/1 mask (1 = repaint) and returns a picture the same size.

    Pass 1 shifts by half a tile, so the old seams form a cross through the centre, and repaints
    the cross. The arms of the cross run out to the picture's edges, and the painter doesn't know
    the picture wraps, so where each arm crosses the wrap edge a short new seam appears (found in
    the 2026-12-04 trial). Pass 2 shifts by a further quarter tile, which brings both arm ends
    into the interior, and repaints a square patch over each. The picture is returned in pass 1's
    orientation. Only the cross and the two patches change; everything else keeps the original
    pixels. Returns (tiled picture, weights of every repainted pixel)."""
    h, w = img.shape[:2]
    shifted = half_shift(img)
    cross = cross_weights(h, w, band, feather)
    out = _paint(shifted, cross, inpaint)

    q = (h // 4, w // 4)
    rolled = np.roll(out, q, axis=(0, 1))
    half = band // 2 + feather
    patches = patch_weights(h, w, [(h // 2 + q[0], q[1]), (q[0], w // 2 + q[1])], half, feather)
    out = np.roll(_paint(rolled, patches, inpaint), (-q[0], -q[1]), axis=(0, 1))
    weights = np.maximum(cross, np.roll(patches, (-q[0], -q[1]), axis=(0, 1)))
    return out.astype(np.float32), weights


def _paint(picture, weights, inpaint):
    mask = (weights > 0).astype(np.float32)
    painted = inpaint(picture, mask)
    if painted.shape != picture.shape:
        raise ValueError(f"inpaint returned {painted.shape}, expected {picture.shape}")
    w3 = weights[..., None]
    return picture * (1.0 - w3) + painted * w3


def prefill(picture: np.ndarray, mask: np.ndarray, sigma: float = 24.0) -> np.ndarray:
    """Replace the masked area with a heavy blur of the picture, so the painter gets no hard edge.

    Without it SDXL turns the old seam's edge, still faintly present at inpaint strength 0.9,
    into a crack running along the repainted cross: a grid when the texture repeats (found in
    the 2026-12-04 hardpan trial, 7 of 8 candidates)."""
    blur = ndimage.gaussian_filter(picture, (sigma, sigma, 0), mode="wrap")
    m = mask[..., None] > 0.5
    return np.where(m, blur, picture).astype(np.float32)


def seam_line(img: np.ndarray, half: int = 6, pieces: int = 8) -> float:
    """Fine detail on a thin strip along the old seam lines (the centre cross of a repaired
    picture) / fine detail everywhere outside the cross. The strip is cut into pieces and the
    busiest piece counts, so a short crack painted along the line is caught too. Today's
    accepted textures score about 0.9-1.0; a crack drawn along the seam scores well above."""
    lum = luminance(img)
    detail = np.abs(lum - ndimage.gaussian_filter(lum, 2.0, mode="wrap"))
    h, w = lum.shape
    weights = cross_weights(h, w, 96 * h // 1024, 32 * h // 1024)
    outside = detail[weights == 0].mean()
    near_x = np.abs(np.arange(w) - (w / 2 - 0.5)) < half
    near_y = np.abs(np.arange(h) - (h / 2 - 0.5)) < half
    worst = 0.0
    for strip in (detail[:, near_x].mean(axis=1), detail[near_y, :].mean(axis=0)):
        for piece in np.array_split(strip, pieces):
            worst = max(worst, float(piece.mean()))
    return worst / max(float(outside), 1e-9)


def band_detail(img: np.ndarray, weights: np.ndarray) -> float:
    """Fine detail inside the repainted cross / outside it. A smeared repair scores low."""
    lum = luminance(img)
    detail = np.abs(lum - ndimage.gaussian_filter(lum, 2.0, mode="wrap"))
    inside = detail[weights > 0.5]
    outside = detail[weights == 0]
    if inside.size == 0 or outside.size == 0:
        return 1.0
    return float(inside.mean() / max(outside.mean(), 1e-9))


def match_tone(painted: np.ndarray, original: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Shift the painted picture so its average colour over the mask equals the original's there.

    SDXL inpainting tends to repaint the cross a little lighter or warmer; this undoes the
    drift without touching the detail. Use it inside the `inpaint` passed to repair()."""
    sel = mask > 0.5
    if not sel.any():
        return painted
    offset = original[sel].mean(axis=0) - painted[sel].mean(axis=0)
    return np.clip(painted + offset, 0.0, 1.0).astype(np.float32)


def band_tone(img: np.ndarray, weights: np.ndarray) -> float:
    """Delta E between the average colour inside the repainted cross and outside it.

    A cross repainted lighter or warmer is smooth at both edges, so the seam score
    misses it, but repeated it shows as a grid. Uses to_lab, defined below."""
    lab = to_lab(img)
    inside = lab[weights > 0.5]
    outside = lab[weights == 0]
    if inside.size == 0 or outside.size == 0:
        return 0.0
    return float(np.linalg.norm(inside.mean(axis=0) - outside.mean(axis=0)))


# ---------------------------------------------------------------------------
# Colour (GT6)
# ---------------------------------------------------------------------------

def _linear(c):
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _encode(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def to_lab(img: np.ndarray) -> np.ndarray:
    lin = _linear(img.reshape(-1, 3).astype(np.float64))
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(xyz), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    lab = np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)
    return lab.reshape(img.shape)


def mean_lab(img: np.ndarray) -> np.ndarray:
    return to_lab(img).reshape(-1, 3).mean(axis=0)


def delta_e(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """CIE76 difference between the two pictures' average colours."""
    return float(np.linalg.norm(mean_lab(img_a) - mean_lab(img_b)))


def _lab_to_linear(lab: np.ndarray) -> np.ndarray:
    """One Lab colour back to linear RGB (inverse of to_lab)."""
    L, a, b = lab
    fy = (L + 16) / 116
    fx, fz = fy + a / 500, fy - b / 200
    inv = lambda t: t ** 3 if t > 6 / 29 else 3 * (6 / 29) ** 2 * (t - 4 / 29)
    xyz = np.array([inv(fx) * 0.95047, inv(fy), inv(fz) * 1.08883])
    m = np.array([[3.2404542, -1.5371385, -0.4985314],
                  [-0.9692660, 1.8760108, 0.0415560],
                  [0.0556434, -0.2040259, 1.0572252]])
    return m @ xyz


def hold_colour(img: np.ndarray, target: np.ndarray, passes: int = 6) -> np.ndarray:
    """Shift img's average colour onto target's, keeping its contrast (GT6).

    Each pass measures the gap between the average Lab colours, turns it into a
    linear-light shift and applies it. Several passes, because the sRGB curve
    and clipping make one shift fall a little short."""
    goal = mean_lab(target)
    out = img.astype(np.float64)
    for _ in range(passes):
        now = mean_lab(out)
        if np.linalg.norm(goal - now) < 0.05:
            break
        shift = _lab_to_linear(goal) - _lab_to_linear(now)
        out = _encode(_linear(out) + shift)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Height and normal (GT2)
# ---------------------------------------------------------------------------

def height_map(img: np.ndarray) -> np.ndarray:
    """A tiling grey height map from the picture's brightness: large shading removed, 0..1."""
    lum = luminance(img).astype(np.float64)
    size = min(lum.shape)
    hp = lum - ndimage.gaussian_filter(lum, size / 16.0, mode="wrap")
    hp = ndimage.gaussian_filter(hp, 1.0, mode="wrap")
    lo, hi = np.percentile(hp, [1, 99])
    return np.clip((hp - lo) / max(hi - lo, 1e-9), 0.0, 1.0).astype(np.float32)


def normal_map(height: np.ndarray, strength: float = 4.0) -> np.ndarray:
    """Tangent-space normal map, OpenGL convention (green = up), as Unity expects."""
    gx = ndimage.sobel(height.astype(np.float64), axis=1, mode="wrap") / 8.0
    gy = ndimage.sobel(height.astype(np.float64), axis=0, mode="wrap") / 8.0
    n = np.stack([-gx * strength, gy * strength, np.ones_like(gx)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return (n * 0.5 + 0.5).astype(np.float32)


# ---------------------------------------------------------------------------
# Previews (GT7)
# ---------------------------------------------------------------------------

def repeat_sheet(img: np.ndarray, n: int = 3, tile: int = 384) -> Image.Image:
    small = to_image(img).resize((tile, tile), Image.LANCZOS)
    sheet = Image.new("RGB", (tile * n, tile * n))
    for i in range(n):
        for j in range(n):
            sheet.paste(small, (j * tile, i * tile))
    return sheet


# Prax's normal camera (world art brief, "Camera and resolvable detail").
PRAX_CAMERA = {"fov_v": 55.0, "pitch": 50.0, "yaw": 35.0, "distance": 18.0, "fog_start": 36.0, "fog_end": 64.0}


def game_view(img: np.ndarray, repeat_m: float, width: int = 1920, height: int = 1080,
              camera: dict = PRAX_CAMERA, ss: int = 2) -> Image.Image:
    """The texture on flat ground as Prax's normal camera sees it at 1080p, with its black fog.

    An approximation: no lighting, shadows, AO, grade or tile blending. It shows
    scale and repetition, which is what the sheet can't."""
    W, H = width * ss, height * ss
    f = H / (2.0 * math.tan(math.radians(camera["fov_v"]) / 2.0))
    pitch, yaw = math.radians(camera["pitch"]), math.radians(camera["yaw"])
    fwd = np.array([math.cos(pitch) * math.sin(yaw), -math.sin(pitch), math.cos(pitch) * math.cos(yaw)])
    right = np.cross(np.array([0.0, 1.0, 0.0]), fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    cam = -fwd * camera["distance"]

    xs = (np.arange(W) + 0.5 - W / 2.0) / f
    ys = -(np.arange(H) + 0.5 - H / 2.0) / f
    X, Y = np.meshgrid(xs, ys)
    ray = right[None, None, :] * X[..., None] + up[None, None, :] * Y[..., None] + fwd[None, None, :]
    ry = ray[..., 1]
    hit = ry < -1e-6
    t = np.where(hit, -cam[1] / np.where(hit, ry, -1.0), 0.0)
    px = cam[0] + t * ray[..., 0]
    pz = cam[2] + t * ray[..., 2]
    dist = t * np.linalg.norm(ray, axis=-1)

    # A small mip chain, picked per pixel by how many texels fall in it.
    base = to_image(img)
    levels = []
    size = img.shape[0]
    while size >= 8 and len(levels) < 8:
        levels.append(np.asarray(base.resize((size, size), Image.LANCZOS), dtype=np.float32) / 255.0)
        size //= 2
    texels_per_m = img.shape[0] / repeat_m
    px_per_m = f / np.maximum(dist, 1e-6)
    level = np.clip(np.floor(np.log2(np.maximum(texels_per_m / px_per_m, 1.0))), 0, len(levels) - 1).astype(int)

    out = np.zeros((H, W, 3), dtype=np.float32)
    u = np.mod(px / repeat_m, 1.0)
    v = np.mod(pz / repeat_m, 1.0)
    for k, tex in enumerate(levels):
        sel = hit & (level == k)
        if not sel.any():
            continue
        n = tex.shape[0]
        out[sel] = tex[(v[sel] * n).astype(int) % n, (u[sel] * n).astype(int) % n]
    fog = np.clip((dist - camera["fog_start"]) / (camera["fog_end"] - camera["fog_start"]), 0.0, 1.0)
    out *= (1.0 - np.where(hit, fog, 1.0))[..., None]
    return to_image(out).resize((width, height), Image.LANCZOS)


def label(im: Image.Image, lines, color=(255, 255, 255)) -> Image.Image:
    im = im.copy()
    d = ImageDraw.Draw(im)
    y = 6
    for line in lines:
        d.rectangle([4, y - 2, 8 + 7 * len(line), y + 12], fill=(0, 0, 0))
        d.text((6, y), line, fill=color)
        y += 16
    return im
