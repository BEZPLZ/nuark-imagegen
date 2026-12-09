# Codex review handoff: tools/icon.py (imagegen commit 092e4a9)

## Ask
Review `tools/icon.py` for correctness bugs in two areas: the stone match check, and ComfyUI start/stop safety.

## Context
`icon.py` drives Prax item-icon production through a local ComfyUI (SDXL + LoRA) on 127.0.0.1:8188.
Subcommands: `brief` (no GPU), `draft`, `finish`. `finish` runs: reskin a Gypsum-white master to the item's tier
stone at 128 px (`reskin_icon.reskin`, which returns the image and a 0..1 stone mask) -> upscale onto grey 1024
(`on_grey_1024`) -> SDXL img2img at denoise 0.4 (`gen`, calls `tools/gen.py`) -> background removal with rembg
(`cut`, full frame kept, no trim) -> resize to 128 -> `match()` compares the median CIELAB of pixels where
`mask > 0.5 and alpha > 128` against the median of the installed material icon. Then `square_trim` + `finish_icon.finish`
for the delivered icon. A PASS is shown on the pick sheet the user reads; nothing is installed automatically.

Limits (constants near the top): colour distance in a*b* must be <= max(3.2, 0.15 * reference chroma); |dL| <= 12.
Calibrated on: accepted Selenite 1.1-2.8 (pass), rejected blue Selenite 5.6-9.3 (flag), Gypsum-white vs Selenite
3.6 (flag), accepted Sandstone 4.1-4.7 (pass, ref chroma ~42.5 so limit 6.4). dL ran -5 to -9 on accepted icons.

ComfyUI handling: `comfy()` returns a Popen only if this script started it (via `groundgen.start_comfy`, which
launches `python_embeded/python.exe ComfyUI/main.py ...` and polls `/system_stats`); `comfy_done()` stops it with
`taskkill /T /F` only in that case and only without `--keep-comfy`. Another session may be using the same ComfyUI.

## Scope
- Open: `Q:/claude/imagegen/tools/icon.py` (focus lines 200-300 and `cmd_finish` 434-490, `cmd_draft`).
- Only if needed: `Q:/claude/imagegen/tools/groundgen.py` lines 185-234 (comfy_up/start_comfy/stop_comfy),
  `Q:/claude/nuark/docs/art-production/tools/reskin_icon.py` (`reskin`, `stone_mask`).
- Out of scope: `brief` text wording, sheet layout, style.

## Questions
1. Does the stone mask (from the 128 px reskin) really line up with the polished, cut, resized image? Any step that
   crops, pads, rescales non-uniformly or recentres (gen.py's ImageScale "crop: center", rembg, LANCZOS)?
2. Can a whole-stone median hide a local off-colour patch badly enough to matter? Cheap better statistic?
3. Are the limits sound given the calibration above (any obvious false PASS / false CHECK)?
4. ComfyUI: any path where a crash or Ctrl+C leaves a ComfyUI we started running, or where we stop one we did
   not start (e.g. two icon.py runs at once, one started it)? Any race in the start check?
5. Anything else that would make `finish` silently produce a wrong result.

## Decided already (do not re-litigate)
Lab over HSV; denoise 0.4; LoRA strength 0.6; two seeds; candidate 0 = reskin only; nothing writes into Prax.

## Output
At most 8 findings, ranked by severity, each: file:line, the defect, a concrete failure scenario, 2-3 lines.
Mark uncertain ones as uncertain. No summary, no praise. Say "no findings" if none.
