"""Trial 14 follow-up: 48 more S2 gravel steps (the user's pick, 2026-12-19), same prompt, new seeds.
Writes out/trial14/s2pool/raw/*.wav + takes.json. Run like generate_steps.py."""
import json
from pathlib import Path
import torchaudio
from stable_audio_3 import StableAudioModel

RAW = Path(__file__).parent / "out" / "trial14" / "s2pool" / "raw"
PROMPT = "one footstep on small stones and grit, muffled low crunch, heavy boot"  # S2 in generate_steps.py
RAW.mkdir(parents=True, exist_ok=True)
model = StableAudioModel.from_pretrained("small-sfx")
log = []
for s in range(101, 149):
    audio = model.generate(prompt=PROMPT, duration=1.5, seed=s)
    torchaudio.save(str(RAW / f"S2-s{s}.wav"), audio[0].float().cpu(), model.model.sample_rate)
    log.append({"name": f"S2-s{s}", "kind": "single", "prompt": PROMPT, "seed": s, "seconds": 1.5})
(RAW.parent / "takes.json").write_text(json.dumps({"sample_rate": model.model.sample_rate, "takes": log}, indent=1))
print(f"wrote {len(log)} takes to {RAW}")
