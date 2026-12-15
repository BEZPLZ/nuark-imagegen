"""Prax item icons, one tool for the whole house recipe (2026-12-09).

Run with the venv python (it needs rembg, numpy, scipy):

  venv\\Scripts\\python.exe tools\\icon.py brief 50 51 52 [--label selenite-armour]
  venv\\Scripts\\python.exe tools\\icon.py draft 50 --prompt "a round leather-strapped skull cap ..." [--n 4]
  venv\\Scripts\\python.exe tools\\icon.py finish 50 --master PATH.png --what "a round leather-strapped skull cap"

brief   No GPU. Writes runs/briefs/<label>/brief.md (one block of questions per item, filled in as far
        as the tables allow) and _neighbours.png (each item's current icon, if any, beside the icons
        it will sit next to). Send both to the user; no drafts until the answers are back.
draft   Text-only (or --like PNG for img2img) drafts of a Gypsum-white master; cut out; one numbered
        contact sheet with the item's neighbours at game size. Output runs/items/<id>/draft-<k>/.
finish  The house recipe from a picked master: stone-forward reskin to the item's tier stone ->
        realism polish (img2img, denoise 0.4, LoRA 0.6, two seeds) -> cut out -> rim and outline
        (finish_icon.py) -> match check of the stone against the installed material icon ->
        numbered contact sheet. Candidate 0 is the reskin without the polish.
        Output runs/items/<id>/finish-<k>/item_<id>-<n>.png.

Nothing is written into the Prax project; the user picks by number, then the pick is installed by hand
(new icons need sprite import settings, see icon-briefs.md). Rules: nuark docs/art-production/ART-RULES.md.
ComfyUI: started here if it is not running (--disable-auto-launch, --fp32-vae) and stopped at the end,
unless --keep-comfy.
"""
import argparse, csv, datetime, json, os, re, subprocess, sys, time, urllib.request

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NUARK = "Q:/claude/nuark"
ART = f"{NUARK}/docs/art-production"
ICONS = f"{NUARK}/Assets/Resources/ItemIcons"
HOST = "http://127.0.0.1:8188"
LORA = "praxicon-v1-000005.safetensors"

sys.path.insert(0, HERE)
sys.path.insert(0, f"{ART}/tools")
import reskin_icon  # noqa: E402  (Prax: MATERIALS, reskin, stone_mask)
import finish_icon  # noqa: E402  (Prax: rim light + outline)

# Draft negatives (as gen_icon.py) and the polish prompts of the 2026-12-08 house recipe.
DRAFT_NEG = ("text, watermark, signature, frame, border, photo, blurry, multiple objects, sprite sheet, "
             "multiple views, hands, person, mannequin, head, table, floor, ground shadow, cropped")
STONE_PROMPT = {
    "Gypsum": "chalk-white carved gypsum slabs, matte cool off-white with soft grey shadow, chipped edges with visible thickness",
    "Selenite": "near-colourless glassy white selenite crystal slabs with long parallel satin fibrous streaks, translucent "
                "edges catching light, chipped edges with visible thickness",
    "Sandstone": "warm tan and ochre sandstone slabs with fine layered grain bands, gritty matte surface, chipped rough "
                 "edges with visible thickness",
    "Limestone": "pale cream limestone slabs with a porous pitted matte surface and tiny fossil shell flecks, chipped rough "
                 "edges with visible thickness",
    "Fluorite": "translucent violet fluorite crystal slabs with green colour bands, glassy cubic cleavage faces catching "
                "light, sharp chipped edges with visible thickness",
    "Gneiss": "carved banded gneiss slabs, dark warm grey with wavy light and dark mineral bands, matte with a faint sheen, chipped edges with visible thickness",
    "Malachite": "green malachite slabs with concentric dark and light green rings, waxy polished sheen, chipped edges "
                 "with visible thickness",
}
POLISH_COMMON = ("realistic materials, worn scuffed leather with creases and stitching, dull dark iron rivets and tabs "
                 "with light rust, one warm key light from the upper left, game inventory icon, single object centred, "
                 "grey background")
POLISH_NEG = "sprite sheet, multiple objects, text, frame, person, body, flat texture, cartoon, plastic, blurry"

# Match check, in CIELAB, two parts (calibrated 2026-12-09 after the Codex review; numbers in reviews/).
# 1. The reskin (candidate 0) against the stone's material icon: catches wrong reskin settings, the cause of the
#    2026-12-08 blue Selenite (colour off 5.6-9.3; accepted Selenite 1.1-2.8, Sandstone 4.1-4.7, Malachite 1.3;
#    Gypsum white as Selenite 3.6). Strong stones vary more, so the limit grows with the stone's chroma.
#    Stones that reskin_icon.py tints or saturates on purpose (TINT, SAT: Limestone, Fluorite) differ from their
#    material icon by design (10.2 and 20.0 on accepted settings), so they are reported, not judged.
MAX_DAB_FLOOR, MAX_DAB_SHARE, MAX_DL = 3.2, 0.15, 12.0
# 2. Each polished candidate against its own reskin, on the same mask: catches the polish drifting the stone.
#    Accepted polishes: colour 0.1-3.9, lightness within 2.4, off-colour share 0-8%, outline overlap 0.99.
#    Off-colour = stone pixels farther from the reskin's median than the reskin's own 90th percentile + 3.
#    A clearly shifted patch on a quarter of the stone gives 15% (flagged); on a tenth, 9% (not flagged: smaller or
#    subtler patches look like the polish's normal local variation, so the eye on the sheet stays the judge;
#    a per-area grid was tried and rejected, natural local drift reached 15.8 on Fluorite).
#    Outline overlap below MIN_OVERLAP means the polish moved or reshaped the object, so the mask is unsure
#    (a 3 px shift gives 0.90).
DRIFT_DAB_FLOOR, DRIFT_DAB_SHARE, DRIFT_DL, MAX_OFF_SHARE, MIN_OVERLAP = 4.0, 0.12, 8.0, 0.12, 0.93

SLOT_BG = (0x15, 0x13, 0x14)      # inventory slot
SHEET_BG = (40, 40, 40)
GAME_PX = 48

# ------------------------------------------------------------------ tables


def tracker():
    with open(f"{ART}/item-icon-tracker.tsv", encoding="utf-8") as f:
        return {r["item_id"]: r for r in csv.DictReader(f, delimiter="\t")}


def briefs_tsv():
    with open(f"{ART}/icon-briefs.tsv", encoding="utf-8") as f:
        return {r["item_id"]: r for r in csv.DictReader(f, delimiter="\t")}


def resolve_src(src):
    """A brief-table source: a master under docs/art-production, or an installed icon file."""
    if not src:
        return None
    p = f"{ART}/{src}" if src.startswith("masters/") else f"{ICONS}/{src}"
    return p if os.path.exists(p) else None


def wrap2(text, n=11):
    """Two short lines for a 48 px label, broken at a space when there is one."""
    if len(text) <= n:
        return text, ""
    cut_at = text.rfind(" ", 0, n + 1)
    cut_at = cut_at if cut_at > 0 else n
    return text[:cut_at], text[cut_at:].strip()[:n]


def installed(item_id):
    p = f"{ICONS}/item_{item_id}.png"
    return p if os.path.exists(p) else None


def stone_of(row, brief_row=None):
    """Tier stone of a piece of gear, or None (materials, consumables, odd tiers, and items whose brief-table row
    names no material: the accessories 230-261 have tiers 10-40 but no stone)."""
    if row.get("category") != "Equipment":
        return None
    if brief_row is not None and "material" in brief_row:
        return brief_row["material"] if brief_row["material"] in reskin_icon.MATERIALS else None
    by_tier = {t: name for name, (t, _) in reskin_icon.MATERIALS.items()}
    try:
        return by_tier.get(int(row.get("tier") or -1))
    except ValueError:
        return None


def material_icon(stone):
    return f"{ICONS}/item_{reskin_icon.MATERIALS[stone][1]}.png"


def neighbours(item_id, rows, k_tier=4, k_slot=3):
    """Installed icons the item will sit beside: same tier first (same stone), then same slot in other tiers."""
    me = rows[item_id]
    same_tier, same_slot = [], []
    for r in rows.values():
        if r["item_id"] == item_id or not installed(r["item_id"]):
            continue
        if r["category"] == me["category"] and r["tier"] == me["tier"]:
            same_tier.append(r)
        elif me["slot"] and r["slot"] == me["slot"]:
            same_slot.append(r)
    same_tier.sort(key=lambda r: (r["slot"] != me["slot"], int(r["item_id"])))
    same_slot.sort(key=lambda r: abs(int(r["tier"] or 0) - int(me["tier"] or 0)))
    return same_tier[:k_tier] + same_slot[:k_slot]


# ------------------------------------------------------------------ pictures


def on_bg(im, size, bg):
    plate = Image.new("RGBA", (size, size), bg + (255,))
    plate.alpha_composite(im.convert("RGBA").resize((size, size), Image.LANCZOS))
    return plate.convert("RGB")


def square_trim(im, margin=0.06):
    box = im.getchannel("A").point(lambda a: 255 if a > 16 else 0).getbbox()
    if not box:
        return im
    im = im.crop(box)
    side = int(max(im.size) * (1 + 2 * margin))
    out = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    out.alpha_composite(im, ((side - im.width) // 2, (side - im.height) // 2))
    return out


def label_cell(text, width, height=30):
    t = Image.new("RGB", (width, height), SHEET_BG)
    d = ImageDraw.Draw(t)
    for i, line in enumerate(text.split("\n")[:3]):
        d.text((2, 1 + i * 10), line, fill=(235, 235, 235))
    return t


def contact_sheet(path, title, candidates, neighbour_rows, extra_refs=()):
    """candidates: [(number, RGBA image, caption)]. Each row: 128 px on grey, 48 px in a slot, then the
    neighbours at 48 px so the pick is made at game size, in company."""
    refs = [(f"{r['item_id']} {r['name']}"[:22], Image.open(installed(r["item_id"]))) for r in neighbour_rows]
    refs = list(extra_refs) + refs
    cell = 150
    width = max(1000, 20 + 128 + 20 + 64 + 20 + len(refs) * 76 + 20)
    row_h = 128 + 40
    sheet = Image.new("RGB", (width, 40 + row_h * max(1, len(candidates))), SHEET_BG)
    d = ImageDraw.Draw(sheet)
    d.text((10, 8), title, fill=(255, 220, 160))
    d.text((10, 22), "Reply with a number (and any change). Right of each: the neighbours at game size.",
           fill=(200, 200, 200))
    for i, (num, im, cap) in enumerate(candidates):
        y = 40 + i * row_h
        d.text((10, y + 50), f"{num}", fill=(255, 220, 160))
        sheet.paste(on_bg(im, 128, (150, 150, 150)), (30, y))
        sheet.paste(on_bg(im, GAME_PX, SLOT_BG), (30 + 128 + 20, y + 40))
        x = 30 + 128 + 20 + GAME_PX + 30
        for name, ref in refs:
            sheet.paste(on_bg(ref, GAME_PX, SLOT_BG), (x, y + 40))
            if i == 0:
                l1, l2 = wrap2(name)
                d.text((x, y + 92), l1, fill=(170, 170, 170))
                d.text((x, y + 102), l2, fill=(170, 170, 170))
            x += 76
        d.text((30, y + 130), cap[:160], fill=(220, 220, 220))
    sheet.save(path)
    _ = cell
    return path


# ------------------------------------------------------------------ ComfyUI


START_LOCK = os.path.join(ROOT, ".comfy-start.lock")
STALE_LOCK_S = 300


def comfy(args):
    """Make sure ComfyUI answers; returns the process if this run started it.

    One starter at a time (Codex review 2026-12-09): a lock file is taken before starting, and a run that finds
    the lock held waits for that start to answer and then uses the server without owning it."""
    import groundgen
    if groundgen.comfy_up(HOST):
        return None
    if args.no_start:
        sys.exit("ComfyUI is not running (drop --no-start to let icon.py start it)")
    end = time.time() + STALE_LOCK_S + 60
    while True:
        try:
            fd = os.open(START_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            break
        except FileExistsError:
            if groundgen.comfy_up(HOST):
                return None
            try:
                if time.time() - os.path.getmtime(START_LOCK) > STALE_LOCK_S:
                    os.remove(START_LOCK)       # a starter that died
                    continue
            except FileNotFoundError:
                continue
            if time.time() > end:
                sys.exit(f"waited too long for another run to start ComfyUI ({START_LOCK})")
            time.sleep(2)
    try:
        if groundgen.comfy_up(HOST):        # started by someone else meanwhile
            return None
        print("starting ComfyUI (no browser tab) ...", flush=True)
        return groundgen.start_comfy(HOST)
    finally:
        os.close(fd)
        os.remove(START_LOCK)


def comfy_busy():
    """True when ComfyUI has queued or running work (another run may be using the server we started)."""
    try:
        with urllib.request.urlopen(HOST + "/queue", timeout=5) as r:
            q = json.load(r)
        return bool(q.get("queue_running") or q.get("queue_pending"))
    except OSError:
        return False


def comfy_done(proc, args):
    import groundgen
    if not proc or args.keep_comfy:
        return
    if comfy_busy():
        print("ComfyUI left running: it has other work queued (another run is using it)")
        return
    groundgen.stop_comfy(proc)
    print("ComfyUI stopped")


def gen(prompt, negative, out, name, n, seed, strength, init=None, denoise=None, steps=None):
    cmd = [sys.executable, f"{HERE}/gen.py", "--prompt", prompt, "--negative", negative, "--n", str(n),
           "--lora", LORA, "--lora-strength", str(strength), "--out", out, "--name", name]
    if seed is not None:
        cmd += ["--seed", str(seed)]
    if steps:
        cmd += ["--steps", str(steps)]
    if init:
        cmd += ["--init", init, "--denoise", str(denoise)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"gen.py failed:\n{r.stderr[-1500:]}")
    return r.stdout.split()


_session = None


def cut(path):
    """Background off, full frame kept (so a mask made on the input still lines up)."""
    global _session
    from rembg import new_session, remove
    if _session is None:
        _session = new_session("birefnet-general")
    return remove(Image.open(path).convert("RGB"), session=_session).convert("RGBA")


def next_dir(base, prefix):
    os.makedirs(base, exist_ok=True)
    k = 1
    while os.path.exists(os.path.join(base, f"{prefix}-{k}")):
        k += 1
    d = os.path.join(base, f"{prefix}-{k}")
    os.makedirs(d)
    return d


def on_grey_1024(im):
    bg = Image.new("RGBA", (1024, 1024), (150, 150, 150, 255))
    bg.alpha_composite(im.convert("RGBA").resize((1024, 1024), Image.LANCZOS))
    return bg.convert("RGB")


# ------------------------------------------------------------------ match check


def lab_pixels(rgba, mask):
    """CIELAB (D65) of the masked pixels, N x 3, or None when too few."""
    c = rgba[..., :3][mask].astype(np.float64) / 255.0
    if len(c) < 20:
        return None
    c = np.where(c > 0.04045, ((c + 0.055) / 1.055) ** 2.4, c / 12.92)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ m.T / np.array([0.9505, 1.0, 1.089])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16 / 116)
    return np.stack([116 * f[:, 1] - 16, 500 * (f[:, 0] - f[:, 1]), 200 * (f[:, 1] - f[:, 2])], axis=1)


def overlap(a128, b128):
    """Outline overlap (intersection over union of the opaque pixels) of two 128 px pictures."""
    a = np.asarray(a128.convert("RGBA"))[..., 3] > 128
    b = np.asarray(b128.convert("RGBA"))[..., 3] > 128
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def _lean(da, db):
    return "cooler/bluer" if db < -abs(da) else "warmer/yellower" if db > abs(da) else "greener" if da < 0 else "redder"


def compare(mine, ref, floor, share, max_dl):
    """Median colour and lightness of two stone-pixel sets; returns (problems, dab, limit, dl)."""
    med, rm = np.median(mine, axis=0), np.median(ref, axis=0)
    da, db, dl = med[1] - rm[1], med[2] - rm[2], med[0] - rm[0]
    dab = float(np.hypot(da, db))
    limit = max(floor, share * float(np.hypot(rm[1], rm[2])))
    bad = []
    if dab > limit:
        bad.append(f"colour ({_lean(da, db)})")
    if abs(dl) > max_dl:
        bad.append("darker" if dl < 0 else "lighter")
    return bad, dab, limit, dl


def stone_px(img128, stone_mask):
    a = np.asarray(img128.convert("RGBA"))
    return lab_pixels(a, (stone_mask > 0.5) & (a[..., 3] > 128))


def match_reskin(reskin128, stone_mask, stone):
    """Candidate 0: the reskin's stone against the installed material icon."""
    mine = stone_px(reskin128, stone_mask)
    ref_im = np.asarray(Image.open(material_icon(stone)).convert("RGBA"))
    ref = lab_pixels(ref_im, ref_im[..., 3] > 128)
    if mine is None or ref is None:
        return "stone CHECK: no stone found", False
    bad, dab, limit, dl = compare(mine, ref, MAX_DAB_FLOOR, MAX_DAB_SHARE, MAX_DL)
    nums = f"colour off {dab:.1f} (limit {limit:.1f}), lightness {dl:+.1f} vs {stone} icon"
    if stone in reskin_icon.TINT or stone in reskin_icon.SAT:
        return f"stone INFO (tinted by design in reskin_icon.py): {nums}", True
    return f"stone {'PASS' if not bad else 'CHECK ' + ', '.join(bad)}: {nums}", not bad


def match_polish(polished128, reskin128, stone_mask):
    """A polished candidate against its own reskin: did the polish move the stone or the shape?"""
    ov = overlap(reskin128, polished128)
    mine, ref = stone_px(polished128, stone_mask), stone_px(reskin128, stone_mask)
    if mine is None or ref is None:
        return f"polish CHECK: no stone found, outline {ov:.2f}", False
    bad, dab, limit, dl = compare(mine, ref, DRIFT_DAB_FLOOR, DRIFT_DAB_SHARE, DRIFT_DL)
    rm = np.median(ref, axis=0)
    far = float(np.percentile(np.hypot(ref[:, 1] - rm[1], ref[:, 2] - rm[2]), 90)) + 3.0
    off = float((np.hypot(mine[:, 1] - rm[1], mine[:, 2] - rm[2]) > far).mean())
    if off > MAX_OFF_SHARE:
        bad.append("off-colour patch")
    if ov < MIN_OVERLAP:
        bad.append("shape moved, mask unsure")
    verdict = "PASS" if not bad else "CHECK " + ", ".join(bad)
    return (f"polish {verdict}: colour {dab:.1f} (limit {limit:.1f}), lightness {dl:+.1f}, off-colour {off:.0%}, "
            f"outline {ov:.2f} vs its reskin"), not bad


# ------------------------------------------------------------------ brief

QUESTIONS = """\
1. **Read:** it is {read_hint}. The one thing it must read as at 48 px, and what it must NOT read as?
2. **Shape:** proportions and size (long or short, one hand or two, single or a pair)?
3. **Colour:** {colour_hint}. Any colour rule beyond that (e.g. stays the same across a processing chain)?
4. **Edit or new:** {edit_hint}
5. **Neighbours:** the row in `_neighbours.png` it sits beside. Anything there it must look like, or unlike?
6. **Plan (Claude's, correct it):** {plan}
"""


def cmd_brief(a):
    rows, briefs = tracker(), briefs_tsv()
    label = a.label or f"{datetime.date.today():%Y-%m-%d}-" + "-".join(a.items[:4])
    out = os.path.join(ROOT, "runs", "briefs", label)
    os.makedirs(out, exist_ok=True)
    lines = [f"# Icon brief: {label}", "",
             f"Written {datetime.date.today():%Y-%m-%d}. Answer under each item (a word is fine where the plan "
             "is right). No drafts run until the answers are back. Rules: "
             "`Q:/claude/nuark/docs/art-production/ART-RULES.md`.", ""]
    sheet_rows, table, old_briefs = [], ["| id | name | slot | tier | icon | brief table | stone |",
                                         "|---|---|---|---|---|---|---|"], set()
    if a.family:
        lines[2] = (f"Written {datetime.date.today():%Y-%m-%d}. One set of questions for the whole family: answer once, "
                    "and name any item that is an exception. No drafts run until the answers are back. Rules: "
                    "`Q:/claude/nuark/docs/art-production/ART-RULES.md`.")
    for item in a.items:
        r = rows.get(item)
        if not r:
            sys.exit(f"item {item} is not in item-icon-tracker.tsv")
        b = briefs.get(item, {})
        stone = stone_of(r, briefs.get(item))
        have = installed(item)
        src = (b.get("source") or "").split(" ")[0]
        src_path = resolve_src(src)
        how = b.get("how") or ("has an icon" if have else "not listed")
        nb = neighbours(item, rows)
        if have:
            edit_hint = ("it HAS an icon (first in its row of `_neighbours.png`). Keep it, edit it (say what), "
                         "or make a new one?")
            plan = "keep the current icon unless you say otherwise"
        elif how == "script" and src_path:
            edit_hint = f"no icon yet; the brief table reskins it from `{src}`. Fine, or new shape?"
            plan = (f"`icon.py finish {item} --master {src_path}` (house recipe, {stone or 'no'} stone); "
                    "drafts only if you want a new shape")
        elif how == "edit" and src_path:
            edit_hint = (f"no icon yet; the brief table makes it as an EDIT of `{src}` (in its row of "
                         "`_neighbours.png`). Edit that one, or new shape?")
            plan = f"`icon.py draft {item} --like {src_path}` (img2img, denoise 0.5-0.6), then `finish` on your pick"
        else:
            edit_hint = "no icon yet and no master: new drafts."
            plan = (f"`icon.py draft {item}` text-only, 4 drafts at LoRA 0.9, then `finish` on your pick"
                    + (f" into {stone}" if stone else ""))
        colour_hint = (f"tier {r['tier']} = {stone}; the match check holds the stone to item_"
                       f"{reskin_icon.MATERIALS[stone][1]}" if stone else "no tier stone")
        if stone and stone not in STONE_PROMPT and not have:
            plan += f". No {stone} polish words yet: Claude proposes them here for your OK"
        read_hint = f"\"{r['name']}\"" + (f" ({r['slot']})" if r["slot"] else f" ({r['category']})")
        if a.family:
            table.append(f"| {item} | {r['name']} | {r['slot'] or '-'} | {r['tier'] or '-'} | "
                         f"{'yes' if have else 'no'} | {how}" + (f" `{src}`" if src else "") + f" | {stone or '-'} |")
            if b.get("brief"):
                # One line per distinct look: drop the per-kind "Edit item_N.png: same object..." lead-in.
                old_briefs.add(re.sub(r"^Edit item_\d+\.png: same object, shape and framing, ", "", b["brief"]))
        else:
            lines += [f"## {item} {r['name']}", "",
                      f"{r['category']} · slot {r['slot'] or '-'} · tier {r['tier'] or '-'} · tracker: {r['status']} · "
                      f"brief table: {how}" + (f" from `{src}`" if src else ""), ""]
            if b.get("brief"):
                lines += [f"> Old brief: {b['brief']}", ""]
            lines += [QUESTIONS.format(read_hint=read_hint, colour_hint=colour_hint, edit_hint=edit_hint, plan=plan),
                      ""]
        own = [("current", Image.open(have))] if have else []
        if src_path:
            own.append(("master" if src.startswith("masters/") else f"from {src}", Image.open(src_path)))
        sheet_rows.append((f"{item} {r['name']}", own, nb, stone))
    if a.family:
        lines += ["## Family questions", "",
                  QUESTIONS.format(read_hint="the family below", colour_hint="see the stone column below",
                                   edit_hint="see the icon and brief-table columns below. Keep, edit or new?",
                                   plan="Claude fills this in before sending"),
                  "## Items", ""] + table + [""]
        if old_briefs:
            lines += ["Old briefs in the table:", ""] + [f"> {t}" for t in sorted(old_briefs)] + [""]
    lines += ["## Rules that touch this batch", "",
              "Claude: list the ART-RULES.md numbers that apply, with one line each, before sending.", ""]
    with open(os.path.join(out, "brief.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines))

    # Neighbour sheet: per item, its own icon/master, then the material icon, then neighbours, all at 48 px.
    row_h, step = 86, 76
    width = 220 + 9 * step
    sheet = Image.new("RGB", (width, 10 + row_h * len(sheet_rows)), SHEET_BG)
    d = ImageDraw.Draw(sheet)
    for i, (name, own, nb, stone) in enumerate(sheet_rows):
        y = 10 + i * row_h
        d.text((8, y + 20), name[:28], fill=(255, 220, 160))
        x = 220
        refs = own + ([(f"{stone} mat.", Image.open(material_icon(stone)))] if stone else []) + \
            [(f"{n['item_id']} {n['name']}", Image.open(installed(n["item_id"]))) for n in nb]
        for lab, im in refs[:9]:
            sheet.paste(on_bg(im, GAME_PX, SLOT_BG), (x, y))
            l1, l2 = wrap2(lab)
            d.text((x, y + 52), l1, fill=(170, 170, 170))
            d.text((x, y + 62), l2, fill=(170, 170, 170))
            x += step
    sheet.save(os.path.join(out, "_neighbours.png"))
    print(os.path.join(out, "brief.md"))
    print(os.path.join(out, "_neighbours.png"))


# ------------------------------------------------------------------ draft


def cmd_draft(a):
    rows = tracker()
    r = rows.get(a.item) or sys.exit(f"item {a.item} is not in item-icon-tracker.tsv")
    out = next_dir(os.path.join(ROOT, "runs", "items", a.item), "draft")
    prompt = a.prompt if a.prompt.startswith("praxicon") else "praxicon, " + a.prompt
    init = None
    if a.like:
        init = os.path.join(out, "_init.png")
        on_grey_1024(Image.open(a.like)).save(init)
    with open(os.path.join(out, "job.txt"), "w", encoding="utf-8") as f:
        f.write(f"item {a.item} {r['name']}\nprompt: {prompt}\navoid: {a.avoid}\nlike: {a.like} denoise {a.denoise}\n"
                f"n {a.n} seed {a.seed} steps {a.steps} lora {LORA}@{a.strength}\n")
    proc = comfy(a)
    try:
        drafts = gen(prompt, DRAFT_NEG + (", " + a.avoid if a.avoid else ""), out, f"i{a.item}", a.n, a.seed,
                     a.strength, init, a.denoise, a.steps)
    finally:
        comfy_done(proc, a)
    os.makedirs(os.path.join(out, "cut"), exist_ok=True)
    cands = []
    for i, p in enumerate(drafts, 1):
        c = square_trim(cut(p))
        cp = os.path.join(out, "cut", f"{i}-" + os.path.basename(p).replace(".png", "-cut.png"))
        c.save(cp)
        cands.append((i, c, os.path.basename(p)))
    extra = [("from", Image.open(a.like))] if a.like else []
    sheet = contact_sheet(os.path.join(out, "_sheet.png"), f"Item {a.item} {r['name']}: drafts ({os.path.basename(out)})",
                          cands, neighbours(a.item, rows), extra)
    print(sheet)
    print("pick ->", f"venv\\Scripts\\python.exe tools\\icon.py finish {a.item} --master "
          f"{os.path.join(out, 'cut', '<n>-...-cut.png')} --what \"...\"")


# ------------------------------------------------------------------ finish


def cmd_finish(a):
    rows = tracker()
    r = rows.get(a.item) or sys.exit(f"item {a.item} is not in item-icon-tracker.tsv")
    stone = a.stone or stone_of(r, briefs_tsv().get(a.item))
    if not stone:
        sys.exit(f"item {a.item} has no tier stone; give --stone (one of {', '.join(reskin_icon.MATERIALS)})")
    if stone not in STONE_PROMPT and not a.stone_prompt:
        sys.exit(f"no polish prompt for {stone} yet; give --stone-prompt and add it to STONE_PROMPT once accepted")
    master = a.master if os.path.isabs(a.master) or os.path.exists(a.master) else f"{ART}/{a.master}"
    if not os.path.exists(master):
        sys.exit(f"master not found: {master}")
    out = next_dir(os.path.join(ROOT, "runs", "items", a.item), "finish")

    # 1. Reskin (stone-forward settings live in reskin_icon.py: DETAIL, SHADE, SAT, TINT).
    if stone == a.source:
        base = Image.open(master).convert("RGBA").resize((128, 128), Image.LANCZOS)
        mask = reskin_icon.stone_mask(np.asarray(base), a.source)
    else:
        base, mask = reskin_icon.reskin(master, stone, a.source)
    base.save(os.path.join(out, "_reskin.png"))
    init = os.path.join(out, "_init.png")
    on_grey_1024(base).save(init)

    # 2. Realism polish.
    prompt = f"praxicon, {a.what}, {a.stone_prompt or STONE_PROMPT[stone]}, {a.common or POLISH_COMMON}"
    with open(os.path.join(out, "job.txt"), "w", encoding="utf-8") as f:
        f.write(f"item {a.item} {r['name']} -> {stone}\nmaster: {master}\nprompt: {prompt}\n"
                f"denoise {a.denoise} lora {LORA}@{a.strength} n {a.n} seed {a.seed}\n")
    proc = comfy(a)
    try:
        raws = gen(prompt, POLISH_NEG, os.path.join(out, "raw"), f"i{a.item}-d{int(a.denoise * 100)}", a.n, a.seed,
                   a.strength, init, a.denoise)
    finally:
        comfy_done(proc, a)

    # 3. Cut, finish, match. Candidate 0 = reskin only.
    cands, report = [], []
    def finish_one(num, full_rgba, aligned128, caption):
        final = finish_icon.finish(square_trim(full_rgba).resize((128, 128), Image.LANCZOS))
        dst = os.path.join(out, f"item_{a.item}-{num}.png")
        final.save(dst)
        text, ok = match_reskin(base, mask, stone) if num == 0 else match_polish(aligned128, base, mask)
        cands.append((num, final, f"{caption} | {text}"))
        report.append(f"{num}: {os.path.basename(dst)} {caption} | {text}")
    finish_one(0, base, base, "reskin only")
    for i, p in enumerate(raws, 1):
        c = cut(p)
        finish_one(i, c, c.resize((128, 128), Image.LANCZOS), os.path.basename(p))
    with open(os.path.join(out, "match.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(report) + "\n")
    extra = [(f"{stone} mat.", Image.open(material_icon(stone)))]
    if installed(a.item):
        extra.insert(0, ("current", Image.open(installed(a.item))))
    sheet = contact_sheet(os.path.join(out, "_sheet.png"),
                          f"Item {a.item} {r['name']} in {stone}: finished candidates ({os.path.basename(out)})",
                          cands, neighbours(a.item, rows), extra)
    print("\n".join(report))
    print(sheet)


# ------------------------------------------------------------------ main


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("brief", help="question round for one or more items (no GPU)")
    b.add_argument("items", nargs="+")
    b.add_argument("--label")
    b.add_argument("--family", action="store_true", help="one question block for the batch plus an item table")

    def comfy_flags(p):
        p.add_argument("--keep-comfy", action="store_true", help="leave ComfyUI running afterwards")
        p.add_argument("--no-start", action="store_true", help="fail instead of starting ComfyUI")
        p.add_argument("--seed", type=int, default=None)
        p.add_argument("--strength", type=float)

    d = sub.add_parser("draft", help="draft masters for one item")
    d.add_argument("item")
    d.add_argument("--prompt", required=True)
    d.add_argument("--avoid", default="", help="extra negative words")
    d.add_argument("--like", help="PNG to start from (img2img), e.g. the current icon")
    d.add_argument("--denoise", type=float, default=0.6)
    d.add_argument("--n", type=int, default=4)
    d.add_argument("--steps", type=int, default=None)
    comfy_flags(d)

    f = sub.add_parser("finish", help="house recipe from a picked master")
    f.add_argument("item")
    f.add_argument("--master", required=True, help="PNG (absolute, relative, or under docs/art-production)")
    f.add_argument("--what", required=True, help="the object in plain words, as in the polish prompts")
    f.add_argument("--stone", help="override the tier stone")
    f.add_argument("--source", default="Gypsum", help="stone the master is painted in")
    f.add_argument("--stone-prompt", help="polish words for a stone not in STONE_PROMPT yet")
    f.add_argument("--common", help="replace the shared polish words (e.g. for a non-leather object)")
    f.add_argument("--denoise", type=float, default=0.4)
    f.add_argument("--n", type=int, default=2)
    comfy_flags(f)

    a = ap.parse_args(argv)
    if a.cmd == "brief":
        cmd_brief(a)
    elif a.cmd == "draft":
        a.strength = a.strength or 0.9
        cmd_draft(a)
    else:
        a.strength = a.strength or 0.6
        a.seed = 4242 if a.seed is None else a.seed
        cmd_finish(a)


if __name__ == "__main__":
    main()
