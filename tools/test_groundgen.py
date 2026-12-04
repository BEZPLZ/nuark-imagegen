"""Pipeline test for groundgen with the offline painter (no GPU, no ComfyUI)."""

import json, os, tempfile, unittest

import numpy as np

import groundgen
import groundlib as g


class OfflineRunTests(unittest.TestCase):
    def run_offline(self, tiling):
        d = tempfile.mkdtemp()
        self.addCleanup(lambda: __import__("shutil").rmtree(d, ignore_errors=True))
        ref = os.path.join(d, "today.png")
        rng = np.random.default_rng(3)
        g.save(rng.random((64, 64, 3)).astype(np.float32) * 0.4 + 0.3, ref)
        sets = os.path.join(d, "sets.tsv")
        with open(sets, "w", encoding="utf-8") as f:
            f.write("\t".join(groundgen.COLUMNS) + "\n")
            f.write(f"held\tdry ground\t\t{ref}\t0.5\t1,2\t256\t{ref}\thold\t7\n")
            f.write("fresh\tscree\t\t\t\t1\t256\t\tfree\t9\n")
        out = os.path.join(d, "out")
        self.assertEqual(groundgen.main([sets, "--offline", "--tiling", tiling, "--n", "2", "--out", out,
                                         "--view-size", "160x90"]), 0)
        for cand in ("held/s7", "held/s8", "fresh/s9", "fresh/s10"):
            for f in ("raw.png", "colour.png", "height.png", "normal.png", "sheet.png", "view-1m.png", "checks.json"):
                self.assertTrue(os.path.exists(os.path.join(out, cand, f)), f"{cand}/{f}")
        self.assertTrue(os.path.exists(os.path.join(out, "held", "s7", "view-2m.png")))
        self.assertTrue(os.path.exists(os.path.join(out, "held", "today-view-2m.png")))
        for name in ("held", "fresh"):
            self.assertTrue(os.path.exists(os.path.join(out, name, "contact.png")))
        with open(os.path.join(out, "held", "s7", "checks.json")) as f:
            return json.load(f), out, sets

    def test_wrap_run_writes_every_file_and_tiles(self):
        c, out, sets = self.run_offline("wrap")
        self.assertEqual(c["tiling"], "wrap")
        self.assertNotIn("band_detail", c)
        self.assertLessEqual(c["seam"]["worst"], g.SEAM_MAX, c)
        self.assertLessEqual(c["delta_e"], g.DELTA_E_MAX, c)
        self.assertTrue(c["power_of_two"])
        self.assertEqual(groundgen.main([sets, "--out", out, "--contact-only"]), 0)

    def test_inpaint_run_writes_every_file(self):
        c, _, _ = self.run_offline("inpaint")
        self.assertEqual(c["tiling"], "inpaint")
        self.assertIn("seam_line", c)
        self.assertLessEqual(c["seam"]["worst"], g.SEAM_MAX, c)


class SetFileTests(unittest.TestCase):
    def write(self, d, row):
        p = os.path.join(d, "sets.tsv")
        with open(p, "w", encoding="utf-8") as f:
            f.write("\t".join(groundgen.COLUMNS) + "\n" + row + "\n")
        return p

    def test_hold_needs_a_compare_picture(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                groundgen.read_sets(self.write(d, "x\tground\t\t\t\t1\t1024\t\thold\t1"))

    def test_size_must_be_a_power_of_two(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                groundgen.read_sets(self.write(d, "x\tground\t\t\t\t1\t1254\t\tfree\t1"))

    def test_hash_rows_are_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(groundgen.read_sets(self.write(d, "#off\tground\t\t\t\t1\t1024\t\tfree\t1")), [])


if __name__ == "__main__":
    unittest.main()
