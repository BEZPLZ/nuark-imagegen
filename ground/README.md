# Ground textures (studio tool 2)

Makes seamless tiling ground textures with local SDXL, and checks that they tile.
Spec and decisions GT1-GT8: `LLM_Library/Develop/StudioTools/SPEC-ground-textures.md`.

## Run

From `Q:/claude/imagegen`:

    venv\Scripts\python.exe tools\groundgen.py ground\sets.tsv --start-comfy [--only hardpan] [--n 4]

`--start-comfy` starts ComfyUI if it isn't already running and stops it at the end.
`--offline` uses a fake painter (no GPU) to test the pipeline. One 1024 candidate takes
about 15-40 s on the RTX 3080 Ti. `--contact-only` rebuilds the contact sheets of a finished run.

## How a texture is made to tile

Default (`--tiling wrap`, the user's pick 2026-12-04): SDXL paints the picture tileable from
the start. Our own ComfyUI nodes in `comfy_nodes/nuark_seamless/` switch every convolution to
wrap-around padding while the ground tool's model and VAE run, then switch it back, so icon
work on the same ComfyUI is untouched. groundgen copies the nodes into ComfyUI's
`custom_nodes` when they are missing or out of date; a ComfyUI already running needs a restart
to load them. No third-party code.

`--tiling inpaint` (spec GT3 a) shifts half a tile and repaints the seam cross. It failed the
2026-12-04 trial: SDXL drew a crack along the repainted band (hardpan) or blurred it (scree),
which shows as a grid. Kept for comparison only.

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

- `contact.png`: one row per candidate, today's texture first: a 2x2 repeat, then the near
  half of the game's camera view at each repeat. Failed candidates are labelled in red.
- `today-view-<r>m.png`: today's texture in the game view.
- `<s{seed}>/`: `colour.png` (the texture), `height.png`, `normal.png` (OpenGL, Y up),
  `raw.png` (before the seam repair), `sheet.png`, `view-<r>m.png`, `checks.json`.

## Automatic checks (GT7): stop broken sets, you accept by eye

| Check | Limit | Catches |
|---|---|---|
| seam | <= 1.15 | an edge that stands out from every other row/column boundary |
| band detail | >= 0.8 | a smeared seam repaint (`inpaint` only) |
| band tone | <= delta E 2 | a seam repaint in a different colour (`inpaint` only) |
| seam line | <= 1.3 | a crack painted along the repainted band (`inpaint` only) |
| power of two | square, 2^n | a size Unity would rescale |
| delta E | <= 3 vs compare, `hold` sets only | a retune that would change the map tint |

Calibration (2026-12-04): the seven accepted Prax ground textures score seam 0.85-1.07;
`SandhavenReclaimedWood.png` (wall planks, not ground) has a real seam at 1.9.

## Broken concrete (ground-look lever 4, 2026-12-04)

The three `concrete-*` sets in `sets.tsv` hold today's colour, but none came out both quieter and
still concrete: light img2img kept the contrast, heavier img2img and text-only drifted into
flagstones and crazy paving. `concrete_quiet.py` builds five finalists, including today's
texture with its contrast scaled about its own mean. **The user picked A, today's concrete at
contrast x0.6** (19 against 33, mean colour unchanged, 1024 px), in
`runs/ground/concrete-quiet/A-today-quiet/colour.png`. It goes into Prax after levers 1 and 2.
