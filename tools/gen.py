"""Generate images through a running local ComfyUI (http://127.0.0.1:8188).

Usage:
  python gen.py --prompt "..." [--negative "..."] [--n 4] [--seed 1] [--steps 30]
                [--cfg 6.5] [--size 1024] [--out DIR] [--name PREFIX]
                [--init IMAGE --denoise 0.55]   # img2img from an existing picture

Writes PNGs to --out and prints their paths. Standard library only.
"""
import argparse, json, os, random, re, shutil, sys, time, urllib.parse, urllib.request, uuid

HOST = "http://127.0.0.1:8188"
CKPT = "sd_xl_base_1.0.safetensors"
RETIRED_PLAN = "Q:/claude/nuark/docs/asset-records/PLAN-lora-replacement.md"


def refuse_retired(lora):
    """praxicon v1 was retired 2026-12-22: nothing new is made with it."""
    if lora and re.split(r"[\\/]", lora.strip())[-1].lower().startswith("praxicon"):
        sys.exit(f"refused: the praxicon LoRA is retired ({lora}). Use plain SDXL. See {RETIRED_PLAN}")


def post(path, data):
    req = urllib.request.Request(HOST + path, data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def upload(path):
    """Upload an init image to ComfyUI's input folder (multipart by hand).

    The uploaded name gets a unique prefix: callers reuse base names (icon.py always writes
    _init.png), and two jobs on one ComfyUI would otherwise overwrite each other's picture."""
    boundary = uuid.uuid4().hex
    name = f"{uuid.uuid4().hex[:8]}-{os.path.basename(path)}"
    with open(path, "rb") as f:
        body = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"{name}\"\r\n"
                f"Content-Type: image/png\r\n\r\n").encode() + f.read() + \
               f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"overwrite\"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode()
    req = urllib.request.Request(HOST + "/upload/image", data=body,
                                 headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    return json.load(urllib.request.urlopen(req))["name"]


def workflow(a, seed):
    refuse_retired(a.lora)
    g = {"ckpt": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": CKPT}}}
    model, clip = ["ckpt", 0], ["ckpt", 1]
    if a.lora:
        g["lora"] = {"class_type": "LoraLoader", "inputs": {"model": model, "clip": clip, "lora_name": a.lora,
                                                            "strength_model": a.lora_strength, "strength_clip": a.lora_strength}}
        model, clip = ["lora", 0], ["lora", 1]
    g.update({
        "pos": {"class_type": "CLIPTextEncode", "inputs": {"text": a.prompt, "clip": clip}},
        "neg": {"class_type": "CLIPTextEncode", "inputs": {"text": a.negative, "clip": clip}},
        "decode": {"class_type": "VAEDecode", "inputs": {"samples": ["sample", 0], "vae": ["ckpt", 2]}},
        "save": {"class_type": "SaveImage", "inputs": {"images": ["decode", 0], "filename_prefix": a.name}},
    })
    if a.init:
        g["load"] = {"class_type": "LoadImage", "inputs": {"image": upload(a.init)}}
        g["scale"] = {"class_type": "ImageScale", "inputs": {"image": ["load", 0], "upscale_method": "lanczos",
                                                             "width": a.size, "height": a.size, "crop": "center"}}
        g["latent"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["scale", 0], "vae": ["ckpt", 2]}}
        denoise = a.denoise
    else:
        g["latent"] = {"class_type": "EmptyLatentImage", "inputs": {"width": a.size, "height": a.size, "batch_size": 1}}
        denoise = 1.0
    g["sample"] = {"class_type": "KSampler", "inputs": {
        "model": model, "positive": ["pos", 0], "negative": ["neg", 0], "latent_image": ["latent", 0],
        "seed": seed, "steps": a.steps, "cfg": a.cfg, "sampler_name": "dpmpp_2m", "scheduler": "karras",
        "denoise": denoise}}
    return g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prompt", required=True)
    p.add_argument("--negative", default="text, watermark, signature, frame, border, photo, blurry, "
                                          "multiple objects, hands, person, ground shadow, cropped")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--cfg", type=float, default=6.5)
    p.add_argument("--size", type=int, default=1024)
    p.add_argument("--lora", help="file name in ComfyUI/models/loras (praxicon is retired and refused)")
    p.add_argument("--lora-strength", type=float, default=0.9)
    p.add_argument("--init")
    p.add_argument("--denoise", type=float, default=0.55)
    p.add_argument("--out", default=".")
    p.add_argument("--name", default="gen")
    a = p.parse_args()
    refuse_retired(a.lora)
    os.makedirs(a.out, exist_ok=True)
    base = a.seed if a.seed is not None else random.randint(0, 2**31)
    ids = [post("/prompt", {"prompt": workflow(a, base + i)})["prompt_id"] for i in range(a.n)]
    for i, pid in enumerate(ids):
        while True:
            h = json.load(urllib.request.urlopen(f"{HOST}/history/{pid}"))
            if pid in h:
                break
            time.sleep(1)
        for node in h[pid]["outputs"].values():
            for img in node.get("images", []):
                q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
                dst = os.path.join(a.out, f"{a.name}-s{base + i}.png")
                with urllib.request.urlopen(f"{HOST}/view?{q}") as r, open(dst, "wb") as f:
                    shutil.copyfileobj(r, f)
                print(dst)


if __name__ == "__main__":
    main()
