set -eu
RV=https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/resolve/1e9f017a7b1eaefb63a1900ea6c5953d2739fd21
TK=https://huggingface.co/darkmaniac7/TokForge-SD15-LCM-Photoreal-b1/resolve/a41ac5137c67645998ea5b3b03cbd27e8d1f8aee
LC=https://huggingface.co/latent-consistency/lcm-lora-sdv1-5/resolve/cf2fced511dbe7e26c8d1d397e728fbab875db4b
for f in unet/config.json unet/diffusion_pytorch_model.safetensors; do curl -fsSL --retry 2 "$RV/$f" -o "sources/$f"; done
curl -fsSL --retry 2 "$LC/pytorch_lora_weights.safetensors" -o sources/lcm.safetensors
for f in README.md unet.mnn alphas.txt vocab.json merges.txt text_encoder.mnn text_encoder.mnn.weight vae_decoder.mnn vae_decoder.mnn.weight; do curl -fsSL --retry 2 "$TK/$f" -o "backup_graph/$f"; done
touch download.ok
