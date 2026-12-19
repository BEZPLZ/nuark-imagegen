"""Trial 14 raw takes: Stable Audio 3 small-sfx gravel footsteps, plus 2-minute wind-only Gale tracks are made
on the nuark side from trial 13's takes (nothing to generate for those).

Two kinds of take:
  single: one footstep per 1.5 s clip (S1-S3, 8 seeds each);
  walk:   an 8 s walking clip per seed (W1-W2, 3 seeds each), sliced into single steps on the nuark side.
Writes 44.1 kHz stereo WAVs to out/trial14/raw/ and takes.json. Run with the stable-audio-3 venv:
    ..\\stable-audio-3\\.venv\\Scripts\\python.exe -I generate_steps.py
"""
import json, time
from pathlib import Path
import torch, torchaudio
from stable_audio_3 import StableAudioModel

RAW = Path(__file__).parent / "out" / "trial14" / "raw"
SINGLE = {
    "S1": "single footstep on loose gravel scree, soft crunch, hiking boot, close up, no click",
    "S2": "one footstep on small stones and grit, muffled low crunch, heavy boot",
    "S3": "slow heavy footstep on a rocky mountain path, crunchy gravel shifting underfoot, soft heel",
}
WALK = {
    "W1": "slow footsteps walking on loose gravel scree, hiking boots, steady walking pace, outdoors, no wind",
    "W2": "person trudging uphill on a stony gravel path, heavy boots crunching, slow steady steps",
}


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    model = StableAudioModel.from_pretrained("small-sfx")
    sr = model.model.sample_rate
    log = []

    def run(name, kind, prompt, seed, seconds):
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        audio = model.generate(prompt=prompt, duration=seconds, seed=seed)
        torch.cuda.synchronize()
        dt = time.time() - t
        torchaudio.save(str(RAW / f"{name}.wav"), audio[0].float().cpu(), sr)
        log.append({"name": name, "kind": kind, "prompt": prompt, "seed": seed, "seconds": seconds,
                    "gen_s": round(dt, 2), "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)})
        print(f"{name:10s} {dt:5.2f}s")

    run("warmup", "warmup", "footstep", 1, 2)
    for key, prompt in SINGLE.items():
        for s in range(31, 39):
            run(f"{key}-s{s}", "single", prompt, s, 1.5)
    for key, prompt in WALK.items():
        for s in (41, 42, 43):
            run(f"{key}-s{s}", "walk", prompt, s, 8)
    log = [t for t in log if t["kind"] != "warmup"]
    (RAW.parent / "takes.json").write_text(json.dumps({"sample_rate": sr, "takes": log}, indent=1))
    print(f"wrote {len(log)} takes to {RAW}")


if __name__ == "__main__":
    main()
