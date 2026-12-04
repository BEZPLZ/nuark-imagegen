#!/usr/bin/env bash
# praxicon LoRA v1: SDXL base, 46 accepted Prax paintings x 10 repeats, 6 epochs (~2760 steps).
# Saves one LoRA per epoch so the epochs can be compared. Stop ComfyUI first (VRAM).
cd /q/claude/imagegen/sd-scripts
source ../train-venv/Scripts/activate
export PYTHONIOENCODING=utf-8 PYTHONUTF8=1
python sdxl_train_network.py \
  --pretrained_model_name_or_path ../ComfyUI_windows_portable/ComfyUI/models/checkpoints/sd_xl_base_1.0.safetensors \
  --train_data_dir ../lora/train --resolution 1024,1024 --caption_extension .txt \
  --output_dir ../lora/output --output_name praxicon-v1 --save_model_as safetensors \
  --network_module networks.lora --network_dim 32 --network_alpha 16 --network_train_unet_only \
  --learning_rate 1e-4 --optimizer_type AdamW8bit --lr_scheduler cosine --lr_warmup_steps 100 \
  --max_train_epochs 6 --save_every_n_epochs 1 --train_batch_size 1 \
  --mixed_precision bf16 --save_precision bf16 --no_half_vae \
  --gradient_checkpointing --sdpa --cache_latents --cache_latents_to_disk --cache_text_encoder_outputs \
  --max_data_loader_n_workers 0 --seed 42
