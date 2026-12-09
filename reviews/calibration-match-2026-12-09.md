# Match check calibration, 2026-12-09 (after the Codex review in reply-codex-icon-py.md)

Verdict on the review: findings 1 (mask alignment, partly: square init means no crop and rembg keeps the frame, but
the polish can move the object), 2 (median hides a patch) and 3 (start race) fixed; 4 (failed start leaks) and 5
(PASS not enforced) declined: the exited-child path has no live process, and the user picks by eye. 6 (limits outside
the calibration set): checked below on Limestone, Fluorite and Malachite.

## Finding of the check: two different questions
- The 2026-12-08 blue Selenite was in the reskin settings (a TINT, since removed); the polish did not move it
  (polish vs its own reskin: 0.1-0.8). So candidate 0 (the reskin) is checked against the material icon, and each
  polished candidate is checked against its own reskin.
- Limestone and Fluorite reskins differ from their material icons by design (reskin_icon TINT/SAT accepted 12-08):
  10.2 and 20.0. Reported as INFO, not judged. Fluorite's icon is violet + green, so its median is a grey middle.

## Numbers (CIELAB a*b* distance of medians, lightness difference)
Reskin vs material icon: Selenite v4 1.1-2.8 PASS, Selenite v3 (blue) 5.6-9.3 CHECK, Gypsum-white as Selenite 3.6
CHECK, Sandstone 1.5 PASS, Malachite 1.3 PASS. Limit max(3.2, 0.15 x chroma).

Polish vs own reskin (helm master, seeds 4242/4243, denoise 0.4): Sandstone 3.9/3.3, Limestone 2.5/1.7,
Fluorite 1.9/2.8, Malachite 2.0/1.1, Selenite v4 0.2-1.5; lightness within 2.4; off-colour share 3-8%;
outline overlap 0.99. Limits: colour max(4.0, 0.12 x chroma), lightness 8, off-colour 12%, overlap 0.93.

Synthetic faults (Malachite candidate): purple patch on 10% of the stone -> off-colour 9%, PASS (undetected);
on 25% -> 15%, CHECK; on 40% -> median colour CHECK. Shift 3 px -> overlap 0.90 CHECK; 6 px 0.81; 10 px 0.71.
Per-area grid (4x4 cells, worst cell) rejected: natural local drift reached 15.8 on Fluorite, a 10% purple patch
14.6, so it cannot separate them.

Limit of the check: patches under about a quarter of the stone, or subtle ones, are left to the eye on the sheet.

## ComfyUI
Start lock `.comfy-start.lock` (stale after 300 s); a run that waited uses the server without owning it. The owner
does not stop a server with queued or running work. Tested with stand-ins (fresh lock, stale lock, busy, idle, not
ours) and one real start/stop run.
