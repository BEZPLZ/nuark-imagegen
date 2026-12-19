"""Smoke test: load SA3 small-sfx, make one short clip, report speed and VRAM."""
import sys, time
from pathlib import Path
import torch, torchaudio
from stable_audio_3 import StableAudioModel

out = Path(__file__).parent / "out"
out.mkdir(exist_ok=True)

t0 = time.time()
model = StableAudioModel.from_pretrained("small-sfx")
print(f"load {time.time()-t0:.1f}s")
sr = model.model.sample_rate

torch.cuda.reset_peak_memory_stats()
t1 = time.time()
audio = model.generate(prompt="wild boar grunting", duration=4, seed=1)
torch.cuda.synchronize()
print(f"gen {time.time()-t1:.2f}s  shape {tuple(audio.shape)}  sr {sr}  dtype {audio.dtype}")
print(f"peak VRAM {torch.cuda.max_memory_allocated()/2**30:.2f} GB")
a = audio[0].float().cpu()
a = a / max(a.abs().max().item(), 1e-9) * 0.9
torchaudio.save(str(out / "smoke-boar.wav"), a, sr)
print("saved", out / "smoke-boar.wav")
