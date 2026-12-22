# Local image generation (replaces Codex image gen)

Started 2026-12-01. Reason: the free Codex account has no image generation.

## What is here

| Path | What |
|---|---|
| `ComfyUI_windows_portable/` | ComfyUI v0.46.0, NVIDIA build (RTX 3080 Ti, 12 GB) |
| `ComfyUI_windows_portable/ComfyUI/models/checkpoints/sd_xl_base_1.0.safetensors` | SDXL base 1.0 (OpenRAIL++, commercial use allowed) |
| `downloads/` | original archives; can be deleted once installed |
| `tools/` | Claude's scripts that call ComfyUI's API |
| `ground/` | studio tool 2, seamless ground textures: set list and notes (see `ground/README.md`) |
| `comfy_nodes/nuark_seamless/` | our own ComfyUI nodes for tileable output; copied into ComfyUI by groundgen |
| `runs/` | generated output (not in git) |

## Licences (Prax is a commercial game)

- OK: SDXL (OpenRAIL++), FLUX.1 **schnell** (Apache 2.0).
- NOT OK without a paid licence: FLUX.1 **dev**.
- Steam asks for an AI-generated-content disclosure on the store page.

## Plan (agreed with the user 2026-12-01)

1. Install ComfyUI portable + SDXL base.  
2. Three-icon trial against the existing briefs (`Q:/claude/nuark/docs/art-production/icon-briefs.md`),
   compared with the accepted Codex masters. SDXL cannot paint transparency: generate on a
   flat background, then cut it out with a background-removal model.
3. If the trial holds: train a style LoRA on the accepted masters, and a `gen_icon.py` Claude calls.

Review loop is unchanged: export at gameplay size, check in game, the user accepts by eye.
Nothing installs into the Prax project without the user.

## Run

Double-click `ComfyUI_windows_portable/run_nvidia_gpu.bat`, then open http://127.0.0.1:8188.
Claude's scripts talk to the same address.

## State

- 2026-12-01: installed and smoke-tested. `tools/gen.py` works (about 15 s per 1024 image).
  Text-only SDXL paints a clean icon but drops the stone slabs (`trial/smoke/smoke-*`).
  img2img from an accepted master at denoise 0.6 keeps the Prax look (`trial/smoke/i2i-*`).
  Next: the three-icon trial, background cut-out, then the style LoRA.
- 2026-12-01: trial 1 (`trial/t1/`, review sheets in `trial/t1/cut/`). ComfyUI must run with
  `--fp32-vae` (bf16 VAE turned parts of images black). Background cut-out: `tools/cutout.py`
  (rembg birefnet-general, venv). Results: A text-only jerkin FAILED (sprite sheets, no stone);
  B cuirass from the jerkin master and C boots from the sabatons master PASS at 42/25 px, and
  Prax's `reskin_icon.py --sheet` repaints both in all nine tiers unchanged.
  Limit: img2img stays near the source shape (the boots did not grow shin plates).
  Next, waiting on the user: style LoRA so text-only prompts and new shapes work.
- 2026-12-01: LoRA v1 trained (`lora/`: 46 accepted Prax paintings, captions start `praxicon`,
  kohya sd-scripts in `sd-scripts/` + `train-venv/` (Python 3.11), `lora/train-v1.sh`, ~40 min).
  Eval `lora/eval/v1/_grid.png` (epochs 3-6 alike; **pick: praxicon-v1-000005**, strength 0.9).
  Text-only now gives the Prax look on NEW shapes (helm, circlet, knife, cuirass) and they
  cut out and reskin in all tiers (`lora/eval/v1/cut/`). Weak: body pieces lose the chest slab,
  one seed in 12 made a sprite sheet, the staff head came out small. Use: prompt starts with
  `praxicon, ...`; generate 4, pick, optionally img2img + LoRA to refine, cutout, reskin sheet.
- 2026-12-01: `tools/gen_icon.py` built (step 3 of the plan). `python tools/gen_icon.py --list`
  shows unpainted masters; `python tools/gen_icon.py <stem> [--like <master stem>] [--prompt ...]`
  writes `runs/<stem>/` (drafts, `cut/_review.png`, `_tiers.png`) in ~75 s for 4 drafts.
  Briefs in icon-masters.tsv predate the 10-04 art direction; the script maps "mineral" to
  chalk-white carved stone held by wide black tabs. First run: armor-head-universal-helm.

- 2026-12-02: ladder icons 1056-1062 accepted in game, committed Prax 7b8d811e. ComfyUI stopped; start it again with ComfyUI_windows_portable/run_nvidia_gpu.bat (keeps --fp32-vae).
- 2026-12-22: **praxicon v1 is retired.** The icon tools run plain SDXL, `gen.py --lora` refuses any `praxicon` file, and the
  five copies ComfyUI could load moved to `retired/praxicon-v1/` (kept as evidence, with `lora/output`; don't delete).
  Why and what next: `Q:/claude/nuark/docs/asset-records/PLAN-lora-replacement.md`. Older notes here are left as written.

## Ground textures (studio tool 2, from 2026-12-04)

Spec: `LLM_Library/Develop/StudioTools/SPEC-ground-textures.md`. Code: `tools/groundlib.py` (checks and
maps, no GPU) and `tools/groundgen.py` (ComfyUI driver). How to run: `ground/README.md`.

Tests (no GPU): `venv\Scripts\python.exe -m unittest discover -s tools -p "test_*.py"`

## Item icons: the agreed process (from 2026-12-09)

Tool: `tools/icon.py` (venv python). Rules: `Q:/claude/nuark/docs/art-production/ART-RULES.md`.

1. **Questions first.** `icon.py brief <ids> --label <family>` writes `runs/briefs/<label>/brief.md` (read, shape,
   colour, edit-or-new, neighbours, Claude's plan; one block per item) and `_neighbours.png` (current icon or master,
   the tier's material icon, the icons it sits beside, all at 48 px). Claude adds the ART-RULES numbers that apply
   and sends both. Ask once per family. No GPU work until the answers are back.
2. **Drafts** (only for a new shape or an edit): `icon.py draft <id> --prompt "..." [--like PNG] [--n 4]` ->
   `runs/items/<id>/draft-<k>/_sheet.png`, numbered, beside the neighbours.
3. **Finish** from the pick: `icon.py finish <id> --master PNG --what "..."` runs the house recipe (reskin to the tier
   stone, polish at denoise 0.4 with two seeds, cut, rim + outline, match check) -> `runs/items/<id>/finish-<k>/`
   with `item_<id>-<n>.png`, `match.txt` and a numbered `_sheet.png`. Candidate 0 is the reskin without the polish.
   About 40 s for one item with ComfyUI already up.
4. The user picks by number; install by hand (sprite meta settings, see icon-briefs.md). A rejection that would
   apply to other items becomes a new line in ART-RULES.md the same day.

ComfyUI is started if needed (no browser tab) and stopped afterwards; `--keep-comfy` leaves it up for a batch.
A run that finds it already running leaves it running; a start lock stops two runs starting it at once, and a
run never stops a server with other work queued. Two jobs may run at once on one server: since 2026-12-09
`gen.py upload()` gives each start picture a unique name in ComfyUI's input folder (before that, every icon.py job
uploaded `_init.png` and parallel jobs drew from each other's picture). Match check (CIELAB): candidate 0, the reskin, against the stone's
material icon (Limestone and Fluorite INFO only: tinted by design); each polished candidate against its own reskin
(colour, lightness, off-colour share, outline overlap). It catches wrong reskin settings, polish drift, moved shapes
and off-colour patches on about a quarter of the stone; smaller patches are left to the eye. Numbers:
`reviews/calibration-match-2026-12-09.md`. Stones without polish words yet
(Gneiss, Hematite, Jasper): pass `--stone-prompt`, then add the accepted words to `STONE_PROMPT`.
