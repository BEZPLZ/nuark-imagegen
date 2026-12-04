"""Draft Prax icon masters from icon-masters.tsv with the praxicon LoRA.

Usage (any python; needs ComfyUI running with --fp32-vae):
  python tools/gen_icon.py armor-head-universal-helm            # one master by file stem
  python tools/gen_icon.py armor-head-universal-helm --n 6 --seed 1000
  python tools/gen_icon.py armor-body-melee-cuirass --like armor-body-melee-jerkin   # img2img from a master
  python tools/gen_icon.py my-knife --prompt "a scrap knife with a ..."             # free prompt
  python tools/gen_icon.py --list                                # unpainted masters

For each draft: generate (gen.py) -> cut out (cutout.py) -> tier reskin sheet (Prax reskin_icon.py).
Writes runs/<stem>/: drafts, cut/*-cut.png, cut/_review.png (game sizes), _tiers.png (all drafts,
every tier). Nothing is written into the Prax project; accepted drafts are copied there by hand,
after the user's review.
"""
import argparse, csv, glob, os, re, subprocess, sys
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ART = "Q:/claude/nuark/docs/art-production"
NUARK = "Q:/claude/nuark"
VENV_PY = os.path.join(ROOT, "venv", "Scripts", "python.exe")
LORA = "praxicon-v1-000005.safetensors"
NEG = ("text, watermark, signature, frame, border, photo, blurry, multiple objects, sprite sheet, "
       "multiple views, hands, person, mannequin, head, table, floor, ground shadow, cropped")
STONE = "chalk-white carved stone"


def masters():
    return list(csv.DictReader(open(f"{ART}/icon-masters.tsv", encoding="utf-8"), delimiter="\t"))


def brief_to_prompt(brief):
    """Old-direction brief -> LoRA vocabulary (stone held by wide black tabs)."""
    p = re.sub(r"\bmineral\b", STONE, brief)
    p = p.replace("Trim:", "Trim is").replace(" (as on the Gypsum Rod, item_3)", "")
    return f"praxicon, {p.rstrip('.')}, each stone held at its edges by wide black tabs, grey background"


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"failed: {' '.join(cmd[:3])}...\n{r.stderr[-1500:]}")
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stem", nargs="?")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--prompt", help="free prompt (praxicon is added if missing)")
    ap.add_argument("--like", help="master stem to start from (img2img)")
    ap.add_argument("--denoise", type=float, default=0.65)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--strength", type=float, default=0.9)
    ap.add_argument("--avoid", default="", help="extra negative-prompt words, e.g. 'bouquet, loose flowers'")
    ap.add_argument("--no-tiers", action="store_true", help="skip the stone reskin sheet (plants, tools, etc.)")
    a = ap.parse_args()

    rows = masters()
    if a.list:
        for r in rows:
            if not os.path.exists(f"{ART}/{r['file']}"):
                print(r["priority"], os.path.splitext(os.path.basename(r["file"]))[0])
        return
    if not a.stem:
        ap.error("give a master stem, or --list")

    if a.prompt:
        prompt = a.prompt if a.prompt.startswith("praxicon") else "praxicon, " + a.prompt
    else:
        row = next((r for r in rows if os.path.basename(r["file"]) == a.stem + ".png"), None)
        if not row:
            sys.exit(f"{a.stem} is not in icon-masters.tsv; use --prompt")
        prompt = brief_to_prompt(row["brief"])

    out = os.path.join(ROOT, "runs", a.stem)
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "prompt.txt"), "a", encoding="utf-8").write(
        f"{prompt}\n  like={a.like} denoise={a.denoise} seed={a.seed} lora={LORA}@{a.strength}\n")

    cmd = [sys.executable, f"{HERE}/gen.py", "--prompt", prompt, "--negative", NEG + (", " + a.avoid if a.avoid else ""), "--n", str(a.n),
           "--lora", LORA, "--lora-strength", str(a.strength), "--out", out, "--name", a.stem]
    if a.seed is not None:
        cmd += ["--seed", str(a.seed)]
    if a.like:
        src = Image.open(f"{ART}/masters/{a.like}.png").convert("RGBA")
        bg = Image.new("RGBA", src.size, (150, 150, 150, 255))
        bg.alpha_composite(src)
        init = os.path.join(out, f"_init-{a.like}.png")
        bg.convert("RGB").save(init)
        cmd += ["--init", init, "--denoise", str(a.denoise)]
    drafts = run(cmd).split()
    print("drafts:", *drafts, sep="\n  ")

    compare = [f"{ART}/masters/{a.like}.png"] if a.like else []
    cuts = run([VENV_PY, f"{HERE}/cutout.py", os.path.join(out, "cut"), *drafts]
               + (["--compare", *compare] if compare else [])).split()

    if a.no_tiers:
        print("review:", os.path.join(out, "cut", "_review.png"))
        return
    sheets = []
    for c in cuts:
        t = c.replace("-cut.png", "-tiers.png")
        run(["python", f"{ART}/tools/reskin_icon.py", "--sheet", c, t])
        sheets.append(t)
    ims = [Image.open(s) for s in sheets]
    W = max(i.width for i in ims)
    big = Image.new("RGB", (W, sum(i.height + 18 for i in ims)), (40, 40, 40))
    d, y = ImageDraw.Draw(big), 0
    for s, i in zip(sheets, ims):
        d.text((6, y + 3), os.path.basename(s), fill=(255, 255, 255))
        big.paste(i, (0, y + 18))
        y += i.height + 18
    big.save(os.path.join(out, "_tiers.png"))
    print("review:", os.path.join(out, "cut", "_review.png"), os.path.join(out, "_tiers.png"), sep="\n  ")


if __name__ == "__main__":
    main()
