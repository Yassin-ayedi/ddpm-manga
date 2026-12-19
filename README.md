# DDPM from Scratch: Manga Panel Generator

A Denoising Diffusion Probabilistic Model written from scratch in PyTorch and trained on
[Manga109](http://www.manga109.org/en/), explained step by step in six Jupyter notebooks.

- **Weights:** https://huggingface.co/yAissin/ddpm-manga

## Results

128×128 samples (epoch 2):

![128px samples](assets/samples_128.png)

64×64 samples (epoch 3):

![64px samples](assets/samples_64.png)

From noise to a panel:

![denoising trajectory](assets/denoising_trajectory.png)

The model picks up the manga look (ink blacks, line work, speech bubbles) but it does not yet draw
coherent characters, and the "text" is not readable Japanese. It was trained for only a few epochs.

## Notebooks (run in order)

| Notebook | What you build |
|---|---|
| `Phase1_Math_and_Theory` | Gaussian noise, forward process, noise schedule, Markov property, quiz |
| `Phase2_Dataset` | Manga109 XML parsing, panel extraction, `Dataset` and `DataLoader` |
| `Phase3_Forward_Process` | Cosine schedule, vectorised `q_sample`, tests |
| `Phase4_UNet` | Time embedding, ResBlock, attention, U-Net |
| `Phase5_Training` | Training loop, AdamW, cosine LR, gradient clipping, checkpoints |
| `Phase5_Training_Colab_128px` | The Google Colab version of Phase 5 used for the 128px run |
| `Phase6_Sampling` | DDPM sampler, denoising trajectory, real vs generated |

Outputs showing real Manga109 panels were removed, because the dataset may not be redistributed.

## Model

| | |
|---|---|
| Network | U-Net, 3 down / 3 up blocks (64, 128, 256 channels), self-attention at the bottleneck |
| Parameters | 9,366,657 |
| Input / output | 1-channel image + timestep → predicted noise |
| Diffusion | T = 1000, cosine schedule (s = 0.008) |
| Loss / optimizer | MSE on noise / AdamW, lr 2e-4, cosine decay, gradient clip 1.0 |

| Run | Resolution | Batch | Epochs saved | Average loss | Hardware |
|---|---|---|---|---|---|
| x64 | 64×64 | 128 | 1, 2, 3 | 0.156, 0.130, 0.126 | RTX 3050 6 GB laptop |
| x128 | 128×128 | 64 | 2 (of 20 planned) | 0.100 | Google Colab |

Losses at different resolutions are not directly comparable.

## Setup

```bash
git clone https://github.com/Yassin-ayedi/ddpm-manga.git
cd ddpm-manga
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For a GPU, install the CUDA build of PyTorch first (see https://pytorch.org/get-started/locally/).

## Generate panels (no dataset needed)

```bash
python sample.py                       # 4 panels, 128px, 50 DDIM steps
python sample.py --steps 1000 -n 16    # full DDPM, much slower
python sample.py --size 64             # the 64px model
```

The weights are downloaded from Hugging Face on first run. From Python:

```python
from huggingface_hub import hf_hub_download
from model import load_model, sample

model = load_model(hf_hub_download("yAissin/ddpm-manga", "model.safetensors"))
images = sample(model, n=4, image_size=128, steps=50, seed=42)   # [4, 1, 128, 128] in [0, 1]
```

## Train again

1. Request Manga109 at http://www.manga109.org/en/ (academic use only) and unpack it here:
   ```
   Manga109/
     images/<BookName>/000.jpg ...
     annotations/<BookName>.xml
   ```
2. Run the notebooks in order.
3. `Phase5_Training` is the local 64px run. For 128px on Google Colab, use `Phase5_Training_Colab_128px`
   and adjust its Google Drive paths to yours.
4. To run `Phase6_Sampling` with the trained checkpoint:
   ```bash
   hf download yAissin/ddpm-manga --include "checkpointsx128/*" --local-dir .
   ```

To resume training, load `model_state`, `optim_state` and `sched_state` as shown in section 5.5.

## Known limitations

- Only a minimum panel side filter is applied during training. `is_good_panel` in Phase 5 is defined but not used.
- No FID or other quantitative evaluation yet.
- Next ideas: train longer, use an EMA of the weights, add class conditioning.

## Data and citation

Trained on Manga109. Its terms allow academic, non-commercial use only.

- Aizawa et al., *Building a Manga Dataset "Manga109" with Annotations for Multimedia Applications*, IEEE MultiMedia 27(2), 2020
- Matsui et al., *Sketch-based Manga Retrieval using Manga109 Dataset*, Multimedia Tools and Applications 76(20), 2017
- Ho et al., *Denoising Diffusion Probabilistic Models*, 2020 (https://arxiv.org/abs/2006.11239)
- Nichol & Dhariwal, *Improved Denoising Diffusion Probabilistic Models*, 2021 (https://arxiv.org/abs/2102.09672)
