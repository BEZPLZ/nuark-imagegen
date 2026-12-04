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

## Ground textures (studio tool 2, from 2026-12-04)

Spec: `LLM_Library/Develop/StudioTools/SPEC-ground-textures.md`. Code: `tools/groundlib.py` (checks and
maps, no GPU) and `tools/groundgen.py` (ComfyUI driver). How to run: `ground/README.md`.

Tests (no GPU): `venv\Scripts\python.exe -m unittest discover -s tools -p "test_*.py"`
