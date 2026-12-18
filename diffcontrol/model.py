"""1D temporal U-Net diffusion policy + ControlNet transition model.

Mirrors the structure of the official implementation
(https://github.com/ir-lab/Diff-Control, model/stateful_module.py) at toy scale:

* ``UNet1D`` is the *base policy*  pi_bar(a[W_t] | o)          (Sec. III-C, "Base Policy")
* ``DiffControl`` wraps a frozen ``UNet1D`` and adds a trainable copy of its
  encoder + middle blocks (the ControlNet / *transition model*) that reads the
  previously generated action window a[W_{t-h}] and injects features into the
  frozen decoder through zero-initialised 1x1 convolutions (Fig. 4).

Because every injection path starts at zero, ``DiffControl`` is *exactly* the base
policy at initialisation; fine-tuning only learns the temporal correction.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        x = t.float()[:, None] * freqs[None]
        return torch.cat([x.sin(), x.cos()], dim=-1)


class Conv1dBlock(nn.Module):
    """Conv1d -> GroupNorm -> Mish"""

    def __init__(self, cin: int, cout: int, k: int, groups: int = 8):
        super().__init__()
        self.block = nn.Sequential(nn.Conv1d(cin, cout, k, padding=k // 2), nn.GroupNorm(groups, cout), nn.Mish())

    def forward(self, x):
        return self.block(x)


class ResidualTemporalBlock(nn.Module):
    """Two conv blocks with the conditioning embedding (diffusion step + observation) added in between."""

    def __init__(self, cin: int, cout: int, cond_dim: int, k: int = 5):
        super().__init__()
        self.b1 = Conv1dBlock(cin, cout, k)
        self.b2 = Conv1dBlock(cout, cout, k)
        self.cond = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, cout))
        self.res = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, c):
        h = self.b1(x) + self.cond(c)[..., None]
        h = self.b2(h)
        return h + self.res(x)


def zero_module(m: nn.Module) -> nn.Module:
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


class UNet1D(nn.Module):
    """Noise-prediction network eps(a_tau, o, tau). Input/output: [B, dim_a, W]."""

    def __init__(self, dim_a: int, dim_obs: int, dims=(64, 128, 256), emb: int = 128):
        super().__init__()
        self.dim_a = dim_a
        self.step_mlp = nn.Sequential(SinusoidalPosEmb(emb), nn.Linear(emb, emb * 4), nn.Mish(), nn.Linear(emb * 4, emb))
        self.obs_mlp = nn.Sequential(nn.Linear(dim_obs, emb), nn.Mish(), nn.Linear(emb, emb))
        cond_dim = 2 * emb

        chans = [dim_a, *dims]
        in_out = list(zip(chans[:-1], chans[1:]))
        n = len(in_out)
        self.downs = nn.ModuleList()
        for i, (ci, co) in enumerate(in_out):
            last = i == n - 1
            self.downs.append(nn.ModuleList([
                ResidualTemporalBlock(ci, co, cond_dim),
                ResidualTemporalBlock(co, co, cond_dim),
                nn.Conv1d(co, co, 3, 2, 1) if not last else nn.Identity(),
            ]))
        mid = chans[-1]
        self.mid1 = ResidualTemporalBlock(mid, mid, cond_dim)
        self.mid2 = ResidualTemporalBlock(mid, mid, cond_dim)
        self.ups = nn.ModuleList()
        for ci, co in reversed(in_out[1:]):
            self.ups.append(nn.ModuleList([
                ResidualTemporalBlock(co * 2, ci, cond_dim),
                ResidualTemporalBlock(ci, ci, cond_dim),
                nn.ConvTranspose1d(ci, ci, 4, 2, 1),
            ]))
        # with dims=(64,128,256): 24 -> 12 -> 6 (encoder), 6 -> 12 -> 24 (decoder).
        # As in the official code / Janner et al., the shallowest skip is not used.
        self.final = nn.Sequential(Conv1dBlock(dims[0], dims[0], 5), nn.Conv1d(dims[0], dim_a, 1))
        self.in_out = in_out

    # ---- pieces reused by the ControlNet wrapper ----
    def embed(self, obs, step):
        return torch.cat([self.step_mlp(step), self.obs_mlp(obs)], dim=-1)

    def encode(self, x, c, downs=None, mid=None):
        downs = self.downs if downs is None else downs
        mid1, mid2 = (self.mid1, self.mid2) if mid is None else mid
        skips = []
        for r1, r2, down in downs:
            x = r2(r1(x, c), c)
            skips.append(x)
            x = down(x)
        x = mid2(mid1(x, c), c)
        return x, skips

    def decode(self, x, skips, c, skip_add=None):
        skips = list(skips)
        for i, (r1, r2, up) in enumerate(self.ups):
            s = skips.pop()
            if skip_add is not None:
                s = s + skip_add[i]
            x = torch.cat([x, s], dim=1)
            x = r2(r1(x, c), c)
            x = up(x)
        return self.final(x)

    def forward(self, x, obs, step):
        c = self.embed(obs, step)
        h, skips = self.encode(x, c)
        return self.decode(h, skips, c)


class DiffControl(nn.Module):
    """Stateful policy eps_theta(a_tau, o, a[W_{t-h}], tau): frozen base + ControlNet transition model."""

    def __init__(self, base: UNet1D):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        # trainable replica of the encoder and middle blocks, initialised from the base weights
        self.copy_downs = copy.deepcopy(base.downs)
        self.copy_mid = nn.ModuleList([copy.deepcopy(base.mid1), copy.deepcopy(base.mid2)])
        for p in list(self.copy_downs.parameters()) + list(self.copy_mid.parameters()):
            p.requires_grad_(True)
        dim_a = base.dim_a
        # zero conv that brings the prior action window into the copy's input
        self.zero_in = zero_module(nn.Conv1d(dim_a, dim_a, 1))
        # zero convs on the outputs that are injected into the frozen decoder
        mid_ch = base.in_out[-1][1]
        self.zero_mid = zero_module(nn.Conv1d(mid_ch, mid_ch, 1))
        # decoder pops skips deepest-first; one zero conv per used skip
        used = [co for (_, co) in base.in_out][::-1][: len(base.ups)]
        self.zero_skips = nn.ModuleList([zero_module(nn.Conv1d(ch, ch, 1)) for ch in used])

    def forward(self, x, obs, prior, step):
        c = self.base.embed(obs, step)
        h, skips = self.base.encode(x, c)
        hc, skips_c = self.base.encode(x + self.zero_in(prior), c, downs=self.copy_downs, mid=self.copy_mid)
        h = h + self.zero_mid(hc)
        skips_c = skips_c[::-1][: len(self.zero_skips)]
        add = [z(s) for z, s in zip(self.zero_skips, skips_c)]
        return self.base.decode(h, skips, c, skip_add=add)

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]
