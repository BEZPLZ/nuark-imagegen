"""Ground textures, studio tool 2 slice A: make seamless ground sets through local ComfyUI.

    venv\\Scripts\\python.exe tools\\groundgen.py ground\\sets.tsv [--only hardpan] [--n 4]
                                [--start-comfy] [--offline] [--view-size 1920x1080]

For every row of the sets TSV (see ground/README.md) and every candidate:
  1. make a picture: txt2img, or img2img from `source` scaled to `size`;
  2. make it tile: by default SDXL paints it tileable from the start, through our own
     nuark_seamless ComfyUI nodes (wrap-around padding; comfy_nodes/, copied in automatically).
     --tiling inpaint instead shifts half a tile and repaints the seam cross (spec GT3 a; failed
     the 2026-12-04 trial: SDXL draws a crack or a blur along the repainted band);
  3. hold its mean colour to `compare` when `colour` is "hold" (GT6);
  4. work out height and normal maps (GT2);
  5. write checks.json (seam, band detail, band tone, seam line, power of two, delta E: GT7), a 3x3 repeat sheet
     and a game-view preview per repeat; then one contact sheet per set, today's texture first.

Output: runs/ground/<set>/<candidate>/ and runs/ground/<set>/contact.png.
--offline swaps ComfyUI for a fake painter, to test the pipeline without the GPU.
"""
import argparse, csv, json, os, subprocess, sys, tempfile, time, urllib.error, urllib.parse, urllib.request

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import groundlib as g  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMFY_DIR = os.path.join(ROOT, "ComfyUI_windows_portable")
DEFAULT_NEGATIVE = ("text, watermark, signature, frame, border, vignette, perspective, horizon, sky, "
                    "shadow of a person, objects, people, blurry, lens blur, depth of field")
COLUMNS = ["id", "prompt", "negative", "source", "denoise", "repeats", "size", "compare", "colour", "seed"]


# ---------------------------------------------------------------- sets

def read_sets(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r.get("id") and not r["id"].startswith("#")]
    sets = []
    for r in rows:
        missing = [c for c in ("id", "prompt") if not (r.get(c) or "").strip()]
        if missing:
            raise ValueError(f"set row {r} is missing {missing}")
        size = int(r.get("size") or 1024)
        if not g.is_power_of_two(size):
            raise ValueError(f"set {r['id']}: size {size} is not a power of two")
        colour = (r.get("colour") or "free").strip()
        if colour not in ("hold", "free"):
            raise ValueError(f"set {r['id']}: colour must be hold or free, not {colour!r}")
        compare = (r.get("compare") or "").strip()
        if colour == "hold" and not compare:
            raise ValueError(f"set {r['id']}: colour hold needs a compare picture")
        sets.append({
            "id": r["id"].strip(),
            "prompt": r["prompt"].strip(),
            "negative": (r.get("negative") or "").strip() or DEFAULT_NEGATIVE,
            "source": (r.get("source") or "").strip(),
            "denoise": float(r.get("denoise") or 0.55),
            "repeats": [float(x) for x in (r.get("repeats") or "1").split(",")],
            "size": size,
            "compare": compare,
            "colour": colour,
            "seed": int(r.get("seed") or 1000),
        })
    return sets


# ---------------------------------------------------------------- painters

class Comfy:
    """Talks to a running ComfyUI. With wrap=True the picture is painted tileable by our own
    nuark_seamless nodes (comfy_nodes/); otherwise core nodes only."""

    def __init__(self, host, steps, cfg, inpaint_denoise, workdir, wrap=False):
        self.host, self.steps, self.cfg, self.inpaint_denoise, self.workdir = host, steps, cfg, inpaint_denoise, workdir
        self.wrap = wrap

    def _post(self, path, data):
        req = urllib.request.Request(self.host + path, data=json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json"})
        return json.load(urllib.request.urlopen(req))

    def _upload(self, arr, name):
        path = os.path.join(self.workdir, name)
        g.save(arr, path)
        import gen  # its multipart upload; HOST is the same default
        gen.HOST = self.host
        return gen.upload(path)

    def _run(self, graph):
        pid = self._post("/prompt", {"prompt": graph})["prompt_id"]
        while True:
            h = json.load(urllib.request.urlopen(f"{self.host}/history/{pid}"))
            if pid in h:
                break
            time.sleep(1)
        status = h[pid].get("status", {})
        if status.get("status_str") == "error":
            raise RuntimeError(f"ComfyUI failed: {json.dumps(status)[:600]}")
        for node in h[pid]["outputs"].values():
            for img in node.get("images", []):
                q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
                with urllib.request.urlopen(f"{self.host}/view?{q}") as r:
                    return np.asarray(Image.open(r).convert("RGB"), dtype=np.float32) / 255.0
        raise RuntimeError("ComfyUI returned no image")

    def _base(self, prompt, negative, wrap=False):
        graph = {
            "ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "sd_xl_base_1.0.safetensors"}},
            "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["ckpt", 1]}},
            "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["ckpt", 1]}},
            "decode": {"class_type": "NuarkSeamlessVAEDecode" if wrap else "VAEDecode",
                       "inputs": {"samples": ["sample", 0], "vae": ["ckpt", 2]}},
            "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": "ground"}},
        }
        if wrap:
            graph["seamless"] = {"class_type": "NuarkSeamlessModel", "inputs": {"model": ["ckpt", 0]}}
        return graph

    def _sampler(self, latent, seed, denoise, wrap=False):
        return {"class_type": "KSampler", "inputs": {
            "model": ["seamless", 0] if wrap else ["ckpt", 0], "positive": ["pos", 0], "negative": ["neg", 0],
            "latent_image": latent,
            "seed": seed, "steps": self.steps, "cfg": self.cfg, "sampler_name": "dpmpp_2m",
            "scheduler": "karras", "denoise": denoise}}

    def make(self, s, seed, source_arr):
        graph = self._base(s["prompt"], s["negative"], self.wrap)
        if source_arr is None:
            graph["latent"] = {"class_type": "EmptyLatentImage",
                               "inputs": {"width": s["size"], "height": s["size"], "batch_size": 1}}
            denoise = 1.0
        else:
            graph["load"] = {"class_type": "LoadImage", "inputs": {"image": self._upload(source_arr, f"{s['id']}-source.png")}}
            graph["latent"] = {"class_type": "NuarkSeamlessVAEEncode" if self.wrap else "VAEEncode",
                               "inputs": {"pixels": ["load", 0], "vae": ["ckpt", 2]}}
            denoise = s["denoise"]
        graph["sample"] = self._sampler(["latent", 0], seed, denoise, self.wrap)
        return self._run(graph)

    def inpaint(self, s, seed, shifted, mask):
        graph = self._base(s["prompt"], s["negative"])
        graph["load"] = {"class_type": "LoadImage", "inputs": {"image": self._upload(shifted, f"{s['id']}-shifted.png")}}
        graph["mask"] = {"class_type": "LoadImageMask", "inputs": {
            "image": self._upload(np.repeat(mask[..., None], 3, axis=2), f"{s['id']}-mask.png"), "channel": "red"}}
        graph["encode"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["load", 0], "vae": ["ckpt", 2]}}
        graph["masked"] = {"class_type": "SetLatentNoiseMask", "inputs": {"samples": ["encode", 0], "mask": ["mask", 0]}}
        graph["sample"] = self._sampler(["masked", 0], seed + 500_000, self.inpaint_denoise)
        return self._run(graph)


class Offline:
    """Fake painter for tests: smoothed noise, tinted to look like ground. No GPU.
    Paints a tileable picture when wrap=True (like the seamless nodes), otherwise not (like SDXL)."""

    def __init__(self, wrap=False):
        self.wrap = wrap

    def make(self, s, seed, source_arr):
        rng = np.random.default_rng(seed)
        n = s["size"]
        mode = "wrap" if self.wrap else "reflect"
        if source_arr is not None:
            noise = ndimage.gaussian_filter(rng.random((n, n, 3)).astype(np.float32), (2, 2, 0), mode=mode)
            return np.clip(source_arr * (1 - s["denoise"]) + noise * s["denoise"], 0, 1).astype(np.float32)
        a = ndimage.gaussian_filter(rng.random((n, n, 3)).astype(np.float32), (3, 3, 0), mode=mode)
        a = (a - a.min()) / (a.max() - a.min())
        return (a * np.array([0.55, 0.45, 0.35], np.float32) + 0.2).astype(np.float32)

    def inpaint(self, s, seed, shifted, mask):
        rng = np.random.default_rng(seed + 500_000)
        fill = ndimage.gaussian_filter(rng.random(shifted.shape).astype(np.float32), (3, 3, 0), mode="reflect")  # like SDXL: does not wrap
        fill = (fill - fill.mean(axis=(0, 1))) / fill.std(axis=(0, 1))
        return (fill * shifted.std(axis=(0, 1)) + shifted.mean(axis=(0, 1))).astype(np.float32)


# ---------------------------------------------------------------- ComfyUI process

NODES_SRC = os.path.join(ROOT, "comfy_nodes", "nuark_seamless")
NODES_DST = os.path.join(COMFY_DIR, "ComfyUI", "custom_nodes", "nuark_seamless")


def deploy_nodes():
    """Copy our seamless nodes into ComfyUI if missing or out of date. Returns True if it copied
    (a running ComfyUI only picks them up when it next starts)."""
    import filecmp, shutil
    src = os.path.join(NODES_SRC, "__init__.py")
    dst = os.path.join(NODES_DST, "__init__.py")
    if os.path.exists(dst) and filecmp.cmp(src, dst, shallow=False):
        return False
    os.makedirs(NODES_DST, exist_ok=True)
    shutil.copyfile(src, dst)
    return True


def comfy_has_nodes(host):
    with urllib.request.urlopen(host + "/object_info/NuarkSeamlessModel") as r:
        return bool(json.load(r))


def comfy_up(host):
    try:
        urllib.request.urlopen(host + "/system_stats", timeout=2)
        return True
    except (urllib.error.URLError, OSError):
        return False


def start_comfy(host, timeout=240):
    log = open(os.path.join(ROOT, "comfy-log.txt"), "ab")
    proc = subprocess.Popen(
        [os.path.join(COMFY_DIR, "python_embeded", "python.exe"), "-s", os.path.join("ComfyUI", "main.py"),
         "--windows-standalone-build", "--fp32-vae", "--disable-auto-launch"],
        cwd=COMFY_DIR, stdout=log, stderr=subprocess.STDOUT)
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise RuntimeError(f"ComfyUI exited with {proc.returncode}; see comfy-log.txt")
        if comfy_up(host):
            return proc
        time.sleep(2)
    stop_comfy(proc)
    raise RuntimeError(f"ComfyUI did not answer within {timeout} s")


def stop_comfy(proc):
    if proc and proc.poll() is None:
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)


# ---------------------------------------------------------------- one set

def run_set(s, painter, out_root, n, view_size, band, feather, tiling="wrap"):
    set_dir = os.path.join(out_root, s["id"])
    os.makedirs(set_dir, exist_ok=True)
    size = s["size"]
    source = g.resize_wrap(g.load_rgb(s["source"]), size) if s["source"] else None
    compare = g.resize_wrap(g.load_rgb(s["compare"]), size) if s["compare"] else None
    vw, vh = view_size

    rows = []
    if compare is not None:
        today = {"name": "today", "colour": compare, "checks": {"seam": g.seam_scores(compare)}}
        rows.append(today)

    for k in range(n):
        seed = s["seed"] + k
        name = f"s{seed}"
        cand_dir = os.path.join(set_dir, name)
        os.makedirs(cand_dir, exist_ok=True)
        t0 = time.time()
        raw = painter.make(s, seed, source)
        if tiling == "wrap":
            tiled, weights = raw, None  # painted tileable: no repair
        else:
            tiled, weights = g.repair(
                raw, lambda shifted, mask: g.match_tone(painter.inpaint(s, seed, g.prefill(shifted, mask), mask), shifted, mask),
                band, feather)
        if s["colour"] == "hold":
            tiled = g.hold_colour(tiled, compare)
        height = g.height_map(tiled)
        normal = g.normal_map(height)

        seam = g.seam_scores(tiled)
        checks = {
            "set": s["id"], "seed": seed, "size": size, "tiling": tiling,
            "seam": seam, "seam_ok": seam["worst"] <= g.SEAM_MAX,
            "power_of_two": g.is_power_of_two(tiled.shape[0]) and tiled.shape[0] == tiled.shape[1],
        }
        if weights is not None:  # the repaint checks only mean something after a repair
            detail, tone, line = g.band_detail(tiled, weights), g.band_tone(tiled, weights), g.seam_line(tiled)
            checks.update({
                "band_detail": detail, "band_detail_ok": detail >= g.BAND_DETAIL_MIN,
                "band_tone": tone, "band_tone_ok": tone <= g.BAND_TONE_MAX,
                "seam_line": line, "seam_line_ok": line <= g.SEAM_LINE_MAX,
            })
        if compare is not None:
            de = g.delta_e(tiled, compare)
            checks["delta_e"] = de
            checks["delta_e_ok"] = de <= g.DELTA_E_MAX if s["colour"] == "hold" else None
        checks["pass"] = all(v for k2, v in checks.items() if k2.endswith("_ok") and v is not None) and checks["power_of_two"]
        checks["seconds"] = round(time.time() - t0, 1)

        g.save(raw, os.path.join(cand_dir, "raw.png"))
        g.save(tiled, os.path.join(cand_dir, "colour.png"))
        Image.fromarray((height * 255).round().astype(np.uint8), "L").save(os.path.join(cand_dir, "height.png"))
        g.save(normal, os.path.join(cand_dir, "normal.png"))
        g.repeat_sheet(tiled).save(os.path.join(cand_dir, "sheet.png"))
        for r in s["repeats"]:
            g.game_view(tiled, r, width=vw, height=vh).save(os.path.join(cand_dir, f"view-{r:g}m.png"))
        with open(os.path.join(cand_dir, "checks.json"), "w", encoding="utf-8") as f:
            json.dump(checks, f, indent=2)
        rows.append({"name": name, "colour": tiled, "checks": checks})
        print(f"{s['id']}/{name}: {'PASS' if checks['pass'] else 'FAIL'} seam {seam['worst']:.2f} " +
              (f"band {checks['band_detail']:.2f} tone {checks['band_tone']:.2f} line {checks['seam_line']:.2f}" if weights is not None else "") + (f" dE {checks['delta_e']:.2f}" if "delta_e" in checks else "") +
              f" ({checks['seconds']} s)", flush=True)

    if compare is not None:
        for r in s["repeats"]:
            g.game_view(compare, r, width=vw, height=vh).save(os.path.join(set_dir, f"today-view-{r:g}m.png"))
    contact(s, rows, os.path.join(set_dir, "contact.png"))
    return [r["checks"] for r in rows if r["name"] != "today"]


def contact(s, rows, path, thumb=480):
    """One row per candidate (today's texture first): a 2x2 repeat, big enough to show a grid,
    then the near (unfogged) half of the game's camera view at each repeat."""
    cols = 1 + len(s["repeats"])
    vw = int(thumb * 16 / 9)
    width = thumb + (cols - 1) * vw
    sheet = Image.new("RGB", (width, thumb * len(rows)), (20, 20, 20))
    for i, row in enumerate(rows):
        y = i * thumb
        sheet.paste(g.repeat_sheet(row["colour"], n=2, tile=thumb // 2).resize((thumb, thumb)), (0, y))
        for j, r in enumerate(s["repeats"]):
            view = g.game_view(row["colour"], r, width=vw, height=thumb * 2, ss=1)
            sheet.paste(view.crop((0, thumb, vw, thumb * 2)), (thumb + j * vw, y))
        c = row["checks"]
        lines = [f"{s['id']} {row['name']}", f"seam {c['seam']['worst']:.2f}"]
        if c.get("band_detail") is not None:
            lines.append(f"band {c['band_detail']:.2f}  tone {c['band_tone']:.2f}  line {c.get('seam_line', float('nan')):.2f}")
        if c.get("delta_e") is not None:
            lines.append(f"dE {c['delta_e']:.2f}")
        if "pass" in c:
            lines.append("PASS" if c["pass"] else "FAIL")
        lines.append("views: " + ", ".join(f"{r:g} m" for r in s["repeats"]))
        sheet.paste(g.label(sheet.crop((0, y, width, y + thumb)), lines,
                            (255, 255, 255) if c.get("pass", True) else (255, 110, 90)), (0, y))
    sheet.save(path)


def rebuild_contact(s, out_root):
    set_dir = os.path.join(out_root, s["id"])
    rows = []
    if s["compare"]:
        compare = g.load_rgb(s["compare"], s["size"])
        rows.append({"name": "today", "colour": compare, "checks": {"seam": g.seam_scores(compare)}})
    for name in sorted(d for d in os.listdir(set_dir) if os.path.isfile(os.path.join(set_dir, d, "checks.json"))):
        with open(os.path.join(set_dir, name, "checks.json"), encoding="utf-8") as f:
            checks = json.load(f)
        rows.append({"name": name, "colour": g.load_rgb(os.path.join(set_dir, name, "colour.png")), "checks": checks})
    contact(s, rows, os.path.join(set_dir, "contact.png"))
    print(os.path.join(set_dir, "contact.png"))


# ---------------------------------------------------------------- main

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("sets")
    p.add_argument("--only", help="comma-separated set ids")
    p.add_argument("--n", type=int, default=4, help="candidates per set")
    p.add_argument("--out", default=os.path.join(ROOT, "runs", "ground"))
    p.add_argument("--host", default="http://127.0.0.1:8188")
    p.add_argument("--start-comfy", action="store_true", help="start ComfyUI if it isn't running, stop it after")
    p.add_argument("--offline", action="store_true", help="fake painter, no ComfyUI (pipeline test)")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=6.0)
    p.add_argument("--tiling", choices=["wrap", "inpaint"], default="wrap",
                   help="wrap: paint tileable with our seamless nodes (default); inpaint: repaint the seam cross")
    p.add_argument("--inpaint-denoise", type=float, default=1.0)
    p.add_argument("--band", type=int, default=96, help="half-width of the repainted cross, px at 1024")
    p.add_argument("--feather", type=int, default=32)
    p.add_argument("--view-size", default="1920x1080")
    p.add_argument("--contact-only", action="store_true", help="rebuild contact sheets from existing output, no painting")
    a = p.parse_args(argv)

    sets = read_sets(a.sets)
    if a.only:
        want = set(a.only.split(","))
        sets = [s for s in sets if s["id"] in want]
        if not sets:
            raise SystemExit(f"no set matches --only {a.only}")
    view_size = tuple(int(x) for x in a.view_size.lower().split("x"))
    if a.contact_only:
        for s in sets:
            rebuild_contact(s, a.out)
        return 0

    proc = None
    with tempfile.TemporaryDirectory(prefix="groundgen-") as work:
        wrap = a.tiling == "wrap"
        if a.offline:
            painter = Offline(wrap)
        else:
            copied = deploy_nodes() if wrap else False
            if not comfy_up(a.host):
                if not a.start_comfy:
                    raise SystemExit(f"ComfyUI is not answering at {a.host}; start it or pass --start-comfy")
                print("starting ComfyUI...", flush=True)
                proc = start_comfy(a.host)
            if wrap and not comfy_has_nodes(a.host):
                stop_comfy(proc)
                raise SystemExit("ComfyUI is running without the nuark_seamless nodes" +
                                 (" (just copied in)" if copied else "") + "; restart ComfyUI and run again")
            painter = Comfy(a.host, a.steps, a.cfg, a.inpaint_denoise, work, wrap)
        try:
            results = []
            for s in sets:
                scale = s["size"] / 1024
                results += run_set(s, painter, a.out, a.n, view_size,
                                   max(8, int(a.band * scale)), max(4, int(a.feather * scale)), a.tiling)
        finally:
            stop_comfy(proc)
    passed = sum(1 for c in results if c["pass"])
    print(f"{passed}/{len(results)} candidates pass the automatic checks; output in {a.out}")
    return 0 if results else 1


if __name__ == "__main__":
    sys.exit(main())
