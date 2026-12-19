"""Trial 13 raw takes: Stable Audio 3 small-sfx, Gale bed + Boar voice set.

Writes 44.1 kHz stereo WAVs to out/trial13/raw/ and takes.json (prompt, seed, seconds, VRAM per take).
The nuark side (Tools/soundtrial/trial13.py) reads them, makes game-format copies, runs checks.py
and writes the listen page. Run with the stable-audio-3 venv:
    ..\\stable-audio-3\\.venv\\Scripts\\python.exe -I generate.py
"""
import json, time
from pathlib import Path
import torch, torchaudio
from stable_audio_3 import StableAudioModel

HERE = Path(__file__).parent
RAW = HERE / "out" / "trial13" / "raw"
GALE_TODAY = Path("Q:/claude/nuark/Logs/sound-samples/bed-Gale.wav")

GALE_PROMPTS = {
    "G1": "cold mountain gale, strong wind gusting over a rocky scree slope, steady roar with rising gusts, no birds, no voices",
    "G2": "howling wind on a high mountain pass, low rumbling gusts, loose grit blowing over stone, desolate, no music",
    "G3": "distant storm wind over bare cliffs, deep whooshing gusts that swell and fade, outdoor ambience, no rain",
}
# Audio-to-audio: today's painted Gale as the starting point (house rule: beds start from today's).
GALE_FROM_TODAY = "cold mountain gale, strong wind gusting over a rocky scree slope, natural recording"

BOAR = {
    "grunt": {
        "B1": "wild boar grunting, short deep snort, close up, outdoors",
        "B2": "angry wild pig grunt and snuffle, single short sound",
        "B3": "large hog low aggressive grunt, one grunt",
    },
    "squeal": {
        "B4": "wild boar squealing, short sharp squeal, close up",
        "B5": "pig shriek, single short high squeal",
    },
    "hurt": {
        "B6": "wounded wild boar pained squeal and grunt, short",
        "B7": "boar yelp of pain, short hurt cry, close up",
    },
}
GALE_SECONDS, BOAR_SECONDS = 20, 3
SEEDS_GALE, SEEDS_BOAR = (11, 12), (21, 22, 23)


def save(name, audio, sr):
    a = audio.float().cpu()
    torchaudio.save(str(RAW / f"{name}.wav"), a, sr)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    model = StableAudioModel.from_pretrained("small-sfx")
    sr = model.model.sample_rate
    log = []

    def run(name, kind, prompt, seed, seconds, **kw):
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        audio = model.generate(prompt=prompt, duration=seconds, seed=seed, **kw)
        torch.cuda.synchronize()
        dt = time.time() - t
        save(name, audio[0], sr)
        rec = {"name": name, "kind": kind, "prompt": prompt, "seed": seed, "seconds": seconds,
               "gen_s": round(dt, 2), "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        rec.update({k: v for k, v in kw.items() if k == "init_noise_level"})
        log.append(rec)
        print(f"{name:22s} {dt:5.2f}s  {rec['vram_gb']:.2f} GB")

    run("warmup", "warmup", "wind", 1, 2)  # first call compiles kernels; keep timings fair

    for key, prompt in GALE_PROMPTS.items():
        for s in SEEDS_GALE:
            run(f"{key}-s{s}", "gale", prompt, s, GALE_SECONDS)

    wav, wsr = torchaudio.load(str(GALE_TODAY))
    wav = wav.repeat(2, 1) if wav.shape[0] == 1 else wav
    wav = torch.cat([wav, wav], dim=1)[:, : int(wsr * GALE_SECONDS)]  # 16 s loop to 20 s
    for level, key in ((0.5, "G4"), (0.7, "G5")):
        for s in SEEDS_GALE:
            run(f"{key}-s{s}", "gale-from-today", GALE_FROM_TODAY, s, GALE_SECONDS,
                init_audio=(wsr, wav), init_noise_level=level)

    for kind, prompts in BOAR.items():
        for key, prompt in prompts.items():
            for s in SEEDS_BOAR:
                run(f"{key}-s{s}", kind, prompt, s, BOAR_SECONDS)

    (RAW.parent / "takes.json").write_text(json.dumps({"sample_rate": sr, "takes": log}, indent=1))
    print(f"wrote {len(log) - 1} takes to {RAW}")


if __name__ == "__main__":
    main()
