"""Training loops and receding-horizon rollouts for the base Diffusion Policy and Diff-Control."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from .diffusion import DDPM
from .model import DiffControl, UNet1D
from .tasks import Task


class EMA:
    def __init__(self, model, decay=0.995):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for ps, pm in zip(self.shadow.parameters(), model.parameters()):
            ps.lerp_(pm, 1 - self.decay)
        for bs, bm in zip(self.shadow.buffers(), model.buffers()):
            bs.copy_(bm)


def _train(model, params, loss_fn, n, steps, bs, lr, log, tag):
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    ema = EMA(model)
    t0, run = time.time(), 0.0
    for it in range(1, steps + 1):
        idx = torch.randint(0, n, (bs,))
        loss = loss_fn(idx)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        ema.update(model)
        run = 0.98 * run + 0.02 * loss.item() if it > 1 else loss.item()
        if log and (it % 500 == 0 or it == steps):
            print(f"  [{tag}] step {it:5d}/{steps}  loss {run:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return ema.shadow


def train_base(task: Task, data, ddpm: DDPM, steps=4000, bs=256, lr=3e-4, log=True):
    """Stage 1: stateless diffusion policy  pi_bar(a[W_t] | o)  trained with Eq. (1)."""
    obs, _, target = data
    net = UNet1D(task.dim_a, task.dim_obs)

    def loss_fn(idx):
        a0, o = target[idx], obs[idx]
        noise = torch.randn_like(a0)
        tau = torch.randint(0, ddpm.T, (len(idx),))
        return F.mse_loss(net(ddpm.add_noise(a0, noise, tau), o, tau), noise)

    return _train(net, list(net.parameters()), loss_fn, len(obs), steps, bs, lr, log, "base")


def train_diffcontrol(base: UNet1D, data, ddpm: DDPM, steps=4000, bs=256, lr=3e-4, log=True):
    """Stage 2: freeze the base, fine-tune the ControlNet transition model with Eq. (5)."""
    obs, prior, target = data
    net = DiffControl(copy.deepcopy(base))
    params = net.trainable_parameters()

    def loss_fn(idx):
        a0, o, p = target[idx], obs[idx], prior[idx]
        noise = torch.randn_like(a0)
        tau = torch.randint(0, ddpm.T, (len(idx),))
        return F.mse_loss(net(ddpm.add_noise(a0, noise, tau), o, p, tau), noise)

    return _train(net, params, loss_fn, len(obs), steps, bs, lr, log, "diff-control")


@torch.no_grad()
def rollout(net, task: Task, ddpm: DDPM, episodes, W=24, h=12, start=0, horizon=None,
            stateful=True, init_prior=None, seed=0):
    """Receding-horizon execution: generate W actions, execute the first h, repeat.

    For Diff-Control the prior fed to the ControlNet is the previously *generated* window
    a[W_{t-h}] (Sec. III-C). Returns executed trajectories [B, horizon, D] and the list of
    generated windows (each [B, W, D]) for plotting / execution-gap analysis.
    """
    B, D = len(episodes), task.dim_a
    horizon = horizon or (task.T - start)
    g = torch.Generator().manual_seed(seed)
    if start == 0:
        pose = np.stack([e.a_pre for e in episodes])
    else:
        pose = np.stack([e.actions[start - 1] for e in episodes])
    prior = torch.zeros(B, D, W) if init_prior is None else init_prior.clone()
    executed, chunks = [], []
    while sum(c.shape[1] for c in executed) < horizon:
        o = torch.from_numpy(np.stack([task.obs(p) for p in pose])).float()
        if stateful:
            fn = lambda x, tau: net(x, o, prior, tau)  # noqa: E731
        else:
            fn = lambda x, tau: net(x, o, tau)  # noqa: E731
        chunk = ddpm.sample(fn, (B, D, W), generator=g).transpose(1, 2)  # [B, W, D]
        chunks.append(chunk.numpy())
        executed.append(chunk[:, :h].numpy())
        pose = executed[-1][:, -1]
        prior = chunk.transpose(1, 2)
    traj = np.concatenate(executed, axis=1)[:, :horizon]
    return traj, chunks


def execution_gap(chunks, h=12):
    """Paper Fig. 8: distance between where the previous window said the robot would be at
    the next replanning step and where the new window starts."""
    gaps = [np.linalg.norm(nxt[:, 0] - prev[:, h], axis=-1) for prev, nxt in zip(chunks[:-1], chunks[1:])]
    return float(np.mean(gaps))
