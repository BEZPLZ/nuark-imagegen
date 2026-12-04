#!/usr/bin/env bash
# Compare praxicon LoRA epochs on six text-only prompts (five are shapes NOT in the training set).
# Needs ComfyUI running with --fp32-vae and the epoch files copied into ComfyUI/models/loras.
# Usage: bash eval.sh <version> <epoch file stem> [<epoch file stem> ...]
cd /q/claude/imagegen
V=$1; shift
NEG="text, watermark, signature, frame, border, photo, blurry, multiple objects, sprite sheet, hands, person, mannequin, head, table, floor, ground shadow, cropped"
declare -A P=(
  [1-jerkin]="praxicon, a refitted oxblood red leather motorcycle jacket with large chalk-white carved stone slabs on chest and shoulders held by wide black tabs and knotted cord, grey background"
  [2-cuirass]="praxicon, a sleeveless oxblood red leather cuirass with layered chalk-white carved stone plates on the chest and stacked stone shoulder plates held by black tabs and iron rivets, grey background"
  [3-helm]="praxicon, an open-faced brown leather helmet with a chalk-white carved stone dome held by black tabs, leather cheek flaps, grey background"
  [4-circlet]="praxicon, a thin indigo cloth circlet with one tall chalk-white carved stone crystal at the front, thin cyan stitching, grey background"
  [5-battlestaff]="praxicon, a two-handed staff of thick dark wood bound in iron bands with a heavy wedge-shaped chalk-white carved stone head, diagonal, grey background"
  [6-knife]="praxicon, a scrap metal knife with a chalk-white carved stone blade and a cord-wrapped handle, diagonal, grey background"
)
for E in "$@"; do
  for k in "${!P[@]}"; do
    python tools/gen.py --n 2 --seed 700 --lora "$E.safetensors" --out "lora/eval/$V" --name "$E--$k" --negative "$NEG" --prompt "${P[$k]}" >/dev/null
  done
  echo "done $E"
done
