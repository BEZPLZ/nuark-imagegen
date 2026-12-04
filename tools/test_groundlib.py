"""Tests for groundlib (no GPU, no ComfyUI).

    venv\\Scripts\\python.exe -m unittest discover -s tools -p "test_*.py"
"""

import unittest

import numpy as np
from scipy import ndimage

import groundlib as g

N = 256


def tileable(seed=1, sigma=3.0):
    """Smoothed noise that tiles: neighbouring pixels are alike, so a seam would show."""
    rng = np.random.default_rng(seed)
    a = rng.random((N, N, 3)).astype(np.float32)
    a = ndimage.gaussian_filter(a, (sigma, sigma, 0), mode="wrap")
    a = (a - a.min()) / (a.max() - a.min())
    return a.astype(np.float32)


def not_tileable(seed=2, sigma=3.0):
    """Smoothed noise cut from a bigger field, so its opposite edges don't match."""
    rng = np.random.default_rng(seed)
    a = rng.random((N * 2, N * 2, 3)).astype(np.float32)
    a = ndimage.gaussian_filter(a, (sigma, sigma, 0), mode="reflect")[:N, :N]
    a = (a - a.min()) / (a.max() - a.min())
    return a.astype(np.float32)


class SeamTests(unittest.TestCase):
    def test_tileable_texture_passes(self):
        s = g.seam_scores(tileable())
        self.assertLessEqual(s["worst"], g.SEAM_MAX, s)

    def test_cut_texture_fails_at_the_wrap(self):
        s = g.seam_scores(not_tileable())
        self.assertGreater(s["wrap_x"], g.SEAM_MAX * 1.5, s)
        self.assertGreater(s["wrap_y"], g.SEAM_MAX * 1.5, s)

    def test_unrepaired_half_shift_moves_the_seam_to_the_centre(self):
        out, _ = g.repair(not_tileable(), lambda shifted, mask: shifted)  # "inpaint" that changes nothing
        s = g.seam_scores(out)
        self.assertLessEqual(max(s["wrap_x"], s["wrap_y"]), g.SEAM_MAX, s)  # old interior: fine
        self.assertGreater(s["centre_x"], g.SEAM_MAX * 1.5, s)               # old seam: caught

    def test_repair_with_a_good_fill_passes(self):
        # A perfect inpainter: the cross is filled from a texture that already tiles with its surroundings.
        base = tileable(seed=5)
        broken = g.half_shift(base).copy()
        broken = np.roll(broken, (N // 2, N // 2), axis=(0, 1))  # = base; now damage only the future cross
        out, weights = g.repair(base, lambda shifted, mask: g.half_shift(base))
        s = g.seam_scores(out)
        self.assertLessEqual(s["worst"], g.SEAM_MAX, s)
        self.assertGreaterEqual(g.band_detail(out, weights), g.BAND_DETAIL_MIN)

    def test_a_painter_that_does_not_wrap_still_tiles(self):
        # SDXL paints the cross arms without knowing the picture wraps, so the arm ends
        # meet badly at the edges unless repair() mends them (found in the slice B trial).
        fresh = lambda shifted, mask: not_tileable(seed=9)
        out, weights = g.repair(tileable(seed=5), fresh)
        s = g.seam_scores(out)
        self.assertLessEqual(s["worst"], g.SEAM_MAX, s)

    def test_a_smeared_repair_fails_band_detail(self):
        smear = lambda shifted, mask: ndimage.gaussian_filter(shifted, (8, 8, 0), mode="wrap")
        out, weights = g.repair(tileable(sigma=1.0), smear)
        self.assertLess(g.band_detail(out, weights), g.BAND_DETAIL_MIN)

    def test_a_tinted_repair_fails_band_tone(self):
        base = tileable(seed=5) * 0.5 + 0.25
        warm = lambda shifted, mask: np.clip(g.half_shift(base) * np.array([1.12, 1.0, 0.88], np.float32), 0, 1)
        out, weights = g.repair(base, warm)
        self.assertGreater(g.band_tone(out, weights), g.BAND_TONE_MAX)
        good, weights = g.repair(base, lambda shifted, mask: g.half_shift(base))
        self.assertLess(g.band_tone(good, weights), g.BAND_TONE_MAX)

    def test_match_tone_fixes_a_tinted_repair(self):
        base = tileable(seed=5) * 0.5 + 0.25
        warm = lambda shifted, mask: np.clip(g.half_shift(base) * np.array([1.12, 1.0, 0.88], np.float32), 0, 1)
        out, weights = g.repair(base, lambda shifted, mask: g.match_tone(warm(shifted, mask), shifted, mask))
        self.assertLess(g.band_tone(out, weights), g.BAND_TONE_MAX)

    def test_a_crack_painted_along_the_old_seam_is_caught(self):
        base = tileable(seed=5, sigma=1.5)
        self.assertLessEqual(g.seam_line(g.half_shift(base)), g.SEAM_LINE_MAX)
        cracked = g.half_shift(base).copy()
        c = N // 2
        cracked[c - 40:c + 40, c - 1:c + 1] *= 0.2  # a short dark crack on the vertical seam line
        self.assertGreater(g.seam_line(cracked), g.SEAM_LINE_MAX)

    def test_prefill_leaves_no_hard_edge_in_the_mask(self):
        shifted = g.half_shift(not_tileable())
        mask = (g.cross_weights(N, N, 48, 16) > 0).astype(np.float32)
        filled = g.prefill(shifted, mask)
        self.assertTrue(np.array_equal(filled[mask == 0], shifted[mask == 0]))
        edge = lambda a: np.abs(np.diff(g.luminance(a), axis=1))[:, N // 2 - 1].mean()
        self.assertLess(edge(filled), edge(shifted) / 3)

    def test_repair_changes_only_the_cross(self):
        img = not_tileable()
        out, weights = g.repair(img, lambda s, m: np.zeros_like(s))
        untouched = weights == 0
        self.assertTrue(np.allclose(out[untouched], g.half_shift(img)[untouched]))

    def test_inpaint_must_return_the_same_size(self):
        with self.assertRaises(ValueError):
            g.repair(tileable(), lambda s, m: s[:10])


class MapTests(unittest.TestCase):
    def test_height_and_normal_tile_when_the_picture_tiles(self):
        h = g.height_map(tileable())
        n = g.normal_map(h)
        self.assertEqual(h.shape, (N, N))
        self.assertTrue(0.0 <= h.min() and h.max() <= 1.0)
        self.assertLessEqual(g.seam_scores(h)["worst"], g.SEAM_MAX)
        self.assertLessEqual(g.seam_scores(n)["worst"], g.SEAM_MAX)

    def test_flat_height_gives_straight_up_normals(self):
        n = g.normal_map(np.full((32, 32), 0.5, np.float32))
        self.assertTrue(np.allclose(n[..., 2], 1.0) and np.allclose(n[..., :2], 0.5))


class ColourTests(unittest.TestCase):
    def test_same_picture_has_no_difference(self):
        a = tileable()
        self.assertAlmostEqual(g.delta_e(a, a), 0.0, places=6)

    def test_hold_colour_brings_a_shifted_picture_back(self):
        target = tileable() * 0.6 + 0.2
        drifted = np.clip(target * np.array([1.15, 0.9, 0.8], np.float32), 0, 1)
        self.assertGreater(g.delta_e(drifted, target), g.DELTA_E_MAX)
        self.assertLess(g.delta_e(g.hold_colour(drifted, target), target), 1.0)

    def test_known_lab_values(self):
        white = np.ones((2, 2, 3), np.float32)
        lab = g.mean_lab(white)
        self.assertAlmostEqual(lab[0], 100.0, places=2)
        self.assertLess(abs(lab[1]) + abs(lab[2]), 0.05)


class PreviewTests(unittest.TestCase):
    def test_game_view_size_and_fog(self):
        flat = np.full((64, 64, 3), 0.8, np.float32)
        im = g.game_view(flat, 1.0, width=320, height=180, ss=1)
        self.assertEqual(im.size, (320, 180))
        a = np.asarray(im, dtype=np.float32)
        self.assertLess(a[:10].mean(), a[-10:].mean())  # the far edge (top) is in the fog

    def test_repeat_sheet(self):
        self.assertEqual(g.repeat_sheet(tileable(), n=3, tile=50).size, (150, 150))

    def test_resize_wrap_keeps_a_texture_tiling(self):
        a = tileable(seed=4)
        out = g.resize_wrap(np.repeat(np.repeat(a, 5, axis=0), 5, axis=1)[:1254, :1254], 256)  # an awkward size
        self.assertEqual(out.shape, (256, 256, 3))
        self.assertLessEqual(g.seam_scores(g.resize_wrap(a[:, :, :], 128))["worst"], g.SEAM_MAX)

    def test_power_of_two(self):
        self.assertTrue(g.is_power_of_two(1024))
        self.assertFalse(g.is_power_of_two(1254))


if __name__ == "__main__":
    unittest.main()
