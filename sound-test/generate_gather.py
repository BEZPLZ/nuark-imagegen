"""Trial 15 raw takes: Stable Audio 3 small-sfx gathering sounds, two prompts per skill, 12 seeds each.
Writes 44.1 kHz stereo WAVs to out/trial15/raw/ and takes.json. Run with the stable-audio-3 venv:
    ..\\stable-audio-3\\.venv\\Scripts\\python.exe -I generate_gather.py
"""
import json, time
from pathlib import Path
import torch, torchaudio
from stable_audio_3 import StableAudioModel

RAW = Path(__file__).parent / "out" / "trial15" / "raw"
PROMPTS = {
    "Salvaging-A": "prying a piece of rusty scrap metal loose, short dull metal scrape and clunk, muffled, close up",
    "Salvaging-B": "one dull low clank of a crowbar on rusted sheet metal, short, muffled",
    "Scrounging-A": "hand rummaging through rubble and junk, short rattle of small rocks and tin, muffled, close up",
    "Scrounging-B": "digging through a pile of debris, soft wood and stone clatter, short",
    "Survival-A": "hand plucking a plant from dry brush, soft leaf rustle and one stem snap, close up",
    "Survival-B": "pulling a root out of soft soil, short earthy tear and rustle",
    "Engineering-A": "hand ratchet wrench turning a bolt, a few soft mechanical clicks, close up, muffled",
    "Engineering-B": "wrench tightening a rusty bolt, short metal creak and soft clunk",
    "Science-A": "small glass vial clink and a soft liquid bubble, close up, gentle",
    "Science-B": "soft tap on a glass jar and a short quiet instrument hum, muffled",
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    model = StableAudioModel.from_pretrained("small-sfx")
    sr = model.model.sample_rate
    model.generate(prompt="clink", duration=2, seed=1)
    log = []
    for key, prompt in PROMPTS.items():
        for seed in range(51, 63):
            t = time.time()
            audio = model.generate(prompt=prompt, duration=1.5, seed=seed)
            torchaudio.save(str(RAW / f"{key}-s{seed}.wav"), audio[0].float().cpu(), sr)
            log.append({"name": f"{key}-s{seed}", "prompt": prompt, "seed": seed, "gen_s": round(time.time() - t, 2)})
    (RAW.parent / "takes.json").write_text(json.dumps({"sample_rate": sr, "takes": log}, indent=1))
    print(f"wrote {len(log)} takes to {RAW}")


if __name__ == "__main__":
    main()
