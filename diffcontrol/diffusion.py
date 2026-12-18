"""Minimal DDPM (Ho et al. 2020) with the settings used by the official Diff-Control code:
50 steps, squared-cosine beta schedule, epsilon prediction, x0 clipping to [-1, 1]."""
from __future__ import annotations

import math

import torch


def cosine_betas(T: int, max_beta: float = 0.999) -> torch.Tensor:
    f = lambda t: math.cos((t + 0.008) / 1.008 * math.pi / 2) ** 2  # noqa: E731
    return torch.tensor([min(1 - f((i + 1) / T) / f(i / T), max_beta) for i in range(T)], dtype=torch.float32)


class DDPM:
    def __init__(self, T: int = 50):
        self.T = T
        self.betas = cosine_betas(T)
        self.alphas = 1 - self.betas
        self.abar = torch.cumprod(self.alphas, 0)
        self.abar_prev = torch.cat([torch.ones(1), self.abar[:-1]])

    def add_noise(self, a0, noise, tau):
        ab = self.abar.to(a0.device)[tau].view(-1, *([1] * (a0.dim() - 1)))
        return ab.sqrt() * a0 + (1 - ab).sqrt() * noise

    @torch.no_grad()
    def sample(self, eps_fn, shape, device="cpu", generator=None):
        """eps_fn(a_tau, tau_batch) -> predicted noise. Returns a_0 in [-1, 1]."""
        x = torch.randn(shape, device=device, generator=generator)
        for t in reversed(range(self.T)):
            tau = torch.full((shape[0],), t, device=device, dtype=torch.long)
            eps = eps_fn(x, tau)
            ab, abp, b, a = self.abar[t], self.abar_prev[t], self.betas[t], self.alphas[t]
            x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
            mean = (abp.sqrt() * b / (1 - ab)) * x0 + (a.sqrt() * (1 - abp) / (1 - ab)) * x
            if t > 0:
                var = b * (1 - abp) / (1 - ab)
                x = mean + var.sqrt() * torch.randn(shape, device=device, generator=generator)
            else:
                x = mean
        return x
