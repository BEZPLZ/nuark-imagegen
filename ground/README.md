# Ground textures (studio tool 2)

Makes seamless tiling ground textures with local SDXL, and checks that they tile.
Spec and decisions GT1-GT8: `LLM_Library/Develop/StudioTools/SPEC-ground-textures.md`.

## Run

From `Q:/claude/imagegen`:

    venv\Scripts\python.exe tools\groundgen.py ground\sets.tsv --start-comfy [--only hardpan] [--n 4]

`--start-comfy` starts ComfyUI if it isn't already running and stops it at the end.
`--offline` uses a fake painter (no GPU) to test the pipeline. One 1024 candidate takes
about 20-40 s on the RTX 3080 Ti (two SDXL passes: the picture, then the seam repaint).

## sets.tsv

One row per set, tab-separated. A row whose id starts with `#` is skipped.

| Column | Meaning |
|---|---|
| id | output folder name |
| prompt | positive prompt |
| negative | empty = the default ground negative in groundgen.py |
| source | img2img from this picture (empty = text only) |
| denoise | img2img strength, 0-1 (ignored for text only) |
| repeats | metres per texture repeat to preview, comma-separated, e.g. `1,2` |
| size | power of two, normally 1024 |
| compare | today's texture: shown first on the contact sheet, and the colour target for `hold` |
| colour | `hold` = keep the mean colour within delta E 3 of `compare` (GT6), `free` = no limit |
| seed | first seed; candidates use seed, seed+1, ... |

## Output: runs/ground/<set>/

- `contact.png`: one row per candidate, today's texture first: a 3x3 repeat sheet, then
  the game's camera view at each repeat. Failed candidates are labelled in red.
- `today-view-<r>m.png`: today's texture in the game view.
- `<s{seed}>/`: `colour.png` (the texture), `height.png`, `normal.png` (OpenGL, Y up),
  `raw.png` (before the seam repair), `sheet.png`, `view-<r>m.png`, `checks.json`.

## Automatic checks (GT7): stop broken sets, you accept by eye

| Check | Limit | Catches |
|---|---|---|
| seam | <= 1.15 | an edge that stands out from every other row/column boundary |
| band detail | >= 0.8 | a smeared seam repaint |
| band tone | <= delta E 2 | a seam repaint in a different colour (shows as a grid when repeated) |
| power of two | square, 2^n | a size Unity would rescale |
| delta E | <= 3 vs compare, `hold` sets only | a retune that would change the map tint |

Calibration (2026-12-04): the seven accepted Prax ground textures score seam 0.85-1.07;
`SandhavenReclaimedWood.png` (wall planks, not ground) has a real seam at 1.9.
