"""Generate manga panels with the trained DDPM."""
import argparse

from huggingface_hub import hf_hub_download
from torchvision.utils import save_image
import torch

from model import load_model, sample

p = argparse.ArgumentParser()
p.add_argument("-n", type=int, default=4)
p.add_argument("--size", type=int, choices=[64, 128], default=128)
p.add_argument("--steps", type=int, default=50, help="below 1000: DDIM, 1000: full DDPM")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--weights", help="local .safetensors or .pt file (default: download)")
p.add_argument("--out", default="panels.png")
a = p.parse_args()

name = "model.safetensors" if a.size == 128 else "model_x64.safetensors"
weights = a.weights or hf_hub_download("yAissin/ddpm-manga", name)
device = "cuda" if torch.cuda.is_available() else "cpu"
images = sample(load_model(weights, device), a.n, a.size, a.steps, a.seed)
save_image(images, a.out, nrow=4)
print("Saved", a.out)
