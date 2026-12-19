"""DDPM from scratch: U-Net, cosine schedule and samplers (extracted from Phase6_Sampling.ipynb)."""
import math

import torch
import torch.nn as nn


def cosine_schedule(T=1000, s=0.008):
    ts  = torch.arange(T, dtype=torch.float64)
    f_t = torch.cos(((ts / T + s) / (1 + s)) * (math.pi / 2)) ** 2
    f_0 = torch.cos(torch.tensor((s / (1 + s)) * (torch.pi / 2))) ** 2
    alpha_bars = (f_t / f_0).clamp(1e-4, 0.9999).float()
    alpha_bars_prev = torch.cat([torch.tensor([1.0]), alpha_bars[:-1]])
    betas  = (1 - alpha_bars / alpha_bars_prev).clamp(0, 0.999)
    alphas = 1.0 - betas
    posterior_variance = (betas * (1 - alpha_bars_prev) / (1 - alpha_bars)).clamp(1e-20)
    return dict(
        T=T, betas=betas, alphas=alphas, alpha_bars=alpha_bars,
        alpha_bars_prev=alpha_bars_prev,
        sqrt_alpha_bars=alpha_bars.sqrt(),
        sqrt_one_minus_alpha_bars=(1 - alpha_bars).sqrt(),
        sqrt_recip_alpha_bars=(1.0 / alpha_bars).sqrt(),
        sqrt_recip_minus_one=(1.0 / alpha_bars - 1).sqrt(),
        posterior_variance=posterior_variance,
    )

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.SiLU(), nn.Linear(dim*4, dim))
    def forward(self, t):
        half  = self.dim // 2
        freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / (half-1))
        args  = t.float().unsqueeze(-1) * freqs
        return self.mlp(torch.cat([args.sin(), args.cos()], dim=-1))

class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim, num_groups=8):
        super().__init__()
        g_in = min(num_groups, in_ch); g_out = min(num_groups, out_ch)
        self.norm1     = nn.GroupNorm(g_in,  in_ch)
        self.conv1     = nn.Conv2d(in_ch,  out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_emb_dim, out_ch)
        self.norm2     = nn.GroupNorm(g_out, out_ch)
        self.conv2     = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip      = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()
        self.act       = nn.SiLU()
    def forward(self, x, t_emb):
        h = self.conv1(self.act(self.norm1(x)))
        h = h + self.act(self.time_proj(t_emb)).unsqueeze(-1).unsqueeze(-1)
        h = self.conv2(self.act(self.norm2(h)))
        return h + self.skip(x)

class AttentionBlock(nn.Module):
    def __init__(self, ch, num_heads=4, num_groups=8):
        super().__init__()
        self.norm = nn.GroupNorm(min(num_groups, ch), ch)
        self.attn = nn.MultiheadAttention(ch, num_heads, batch_first=True)
    def forward(self, x):
        B, C, H, W = x.shape
        h = self.norm(x).view(B, C, H*W).permute(0, 2, 1)
        h, _ = self.attn(h, h, h, need_weights=False)
        return x + h.permute(0, 2, 1).view(B, C, H, W)

class DownBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_emb_dim):
        super().__init__()
        self.res1 = ResBlock(in_ch, out_ch, time_emb_dim)
        self.res2 = ResBlock(out_ch, out_ch, time_emb_dim)
        self.down = nn.Conv2d(out_ch, out_ch, 4, stride=2, padding=1)
    def forward(self, x, t_emb):
        h = self.res2(self.res1(x, t_emb), t_emb)
        return self.down(h), h

class UpBlock(nn.Module):
    def __init__(self, in_ch, out_ch, skip_ch, time_emb_dim):
        super().__init__()
        self.up   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.res1 = ResBlock(in_ch+skip_ch, out_ch, time_emb_dim)
        self.res2 = ResBlock(out_ch, out_ch, time_emb_dim)
    def forward(self, x, skip, t_emb):
        return self.res2(self.res1(torch.cat([self.up(x), skip], 1), t_emb), t_emb)

class UNet(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, time_emb_dim=256):
        super().__init__()
        ch = base_ch
        self.time_embed = SinusoidalTimeEmbedding(time_emb_dim)
        self.init_conv  = nn.Conv2d(in_ch, ch, 3, padding=1)
        self.down1 = DownBlock(ch,   ch,   time_emb_dim)
        self.down2 = DownBlock(ch,   ch*2, time_emb_dim)
        self.down3 = DownBlock(ch*2, ch*4, time_emb_dim)
        self.bot1  = ResBlock(ch*4, ch*4, time_emb_dim)
        self.bot_a = AttentionBlock(ch*4)
        self.bot2  = ResBlock(ch*4, ch*4, time_emb_dim)
        self.up3   = UpBlock(ch*4, ch*2, ch*4, time_emb_dim)
        self.up2   = UpBlock(ch*2, ch,   ch*2, time_emb_dim)
        self.up1   = UpBlock(ch,   ch,   ch,   time_emb_dim)
        self.out_n = nn.GroupNorm(min(8,ch), ch)
        self.out_c = nn.Conv2d(ch, in_ch, 3, padding=1)
        self.act   = nn.SiLU()
    def forward(self, x, t):
        te  = self.time_embed(t)
        x   = self.init_conv(x)
        x, s1 = self.down1(x, te)
        x, s2 = self.down2(x, te)
        x, s3 = self.down3(x, te)
        x  = self.bot2(self.bot_a(self.bot1(x, te)), te)
        x  = self.up3(x, s3, te)
        x  = self.up2(x, s2, te)
        x  = self.up1(x, s1, te)
        return self.out_c(self.act(self.out_n(x)))


def load_model(weights_path, device="cpu"):
    """Load .safetensors weights, or a full training checkpoint (.pt)."""
    model = UNet(in_ch=1, base_ch=64, time_emb_dim=256)
    if str(weights_path).endswith(".safetensors"):
        from safetensors.torch import load_file
        state = load_file(weights_path)
    else:
        state = torch.load(weights_path, map_location="cpu", weights_only=True)["model_state"]
    model.load_state_dict(state)
    return model.to(device).eval()


@torch.no_grad()
def sample(model, n=4, image_size=128, steps=50, seed=None):
    """Generate n grayscale images in [0, 1], shape [n, 1, size, size].

    steps < 1000 uses stochastic DDIM (fast); steps >= 1000 uses full DDPM.
    """
    device = next(model.parameters()).device
    sch = cosine_schedule(1000)
    gen = torch.Generator().manual_seed(int(seed)) if seed is not None else None
    noise = lambda: torch.randn(n, 1, image_size, image_size, generator=gen).to(device)
    x = noise()
    ddpm = steps >= sch["T"]
    ts = torch.linspace(sch["T"] - 1, 0, min(steps, sch["T"])).round().long().tolist()
    for i, t in enumerate(ts):
        eps = model(x, torch.full((n,), t, device=device, dtype=torch.long))
        ab = sch["alpha_bars"][t].item()
        ab_prev = sch["alpha_bars"][ts[i + 1]].item() if i + 1 < len(ts) else 1.0
        x0 = ((x - math.sqrt(1 - ab) * eps) / math.sqrt(ab)).clamp(-1, 1)
        if ddpm:  # Algorithm 2, same posterior as the notebook
            beta, alpha = sch["betas"][t].item(), sch["alphas"][t].item()
            prev = sch["alpha_bars_prev"][t].item()
            x = (math.sqrt(prev) * beta * x0 + math.sqrt(alpha) * (1 - prev) * x) / (1 - ab)
            if t > 0:
                x = x + sch["posterior_variance"][t].sqrt().item() * noise()
        else:  # DDIM with eta = 1: fewer steps, noise kept so ink texture survives
            eps = (x - math.sqrt(ab) * x0) / math.sqrt(1 - ab)
            var = (1 - ab_prev) / (1 - ab) * (1 - ab / ab_prev)
            x = math.sqrt(ab_prev) * x0 + math.sqrt(max(1 - ab_prev - var, 0)) * eps
            if i + 1 < len(ts):
                x = x + math.sqrt(var) * noise()
    return ((x.clamp(-1, 1) + 1) / 2).cpu()
