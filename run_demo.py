"""Diff-Control toy demo: train a stateless Diffusion Policy and a stateful Diff-Control
policy on two ambiguous tasks, roll them out with receding-horizon control and compare.

    python run_demo.py                 # both tasks, default budget (~CPU friendly)
    python run_demo.py --task drum --steps 2000
"""
from __future__ import annotations

import argparse
import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from diffcontrol.diffusion import DDPM  # noqa: E402
from diffcontrol.policy import execution_gap, rollout, train_base, train_diffcontrol  # noqa: E402
from diffcontrol.tasks import CosineTask, DrumTask, make_dataset, window  # noqa: E402

W, H = 24, 12  # prediction window and execution horizon (paper defaults)
C_GT, C_PRIOR, C_DP, C_DC = "#777777", "#2f6fdf", "#e0732c", "#1b9e5a"


def get_models(task, args, ddpm, ckpt_dir):
    path = os.path.join(ckpt_dir, f"{task.name}.pt")
    data = make_dataset(task, args.demos, W, H, seed=0)
    from diffcontrol.model import DiffControl, UNet1D

    base = UNet1D(task.dim_a, task.dim_obs)
    dc = DiffControl(UNet1D(task.dim_a, task.dim_obs))
    if os.path.exists(path) and not args.retrain:
        sd = torch.load(path)
        base.load_state_dict(sd["base"])
        dc.load_state_dict(sd["dc"])
        print(f"[{task.name}] loaded {path}")
    else:
        print(f"[{task.name}] {args.demos} demos -> {len(data[0])} training windows")
        torch.manual_seed(0)
        base = train_base(task, data, ddpm, steps=args.steps)
        dc = train_diffcontrol(base, data, ddpm, steps=args.steps)
        os.makedirs(ckpt_dir, exist_ok=True)
        torch.save({"base": base.state_dict(), "dc": dc.state_dict()}, path)
    return base.eval(), dc.eval()


def sample_at_state(net, ddpm, o, prior, n, stateful, seed=0):
    g = torch.Generator().manual_seed(seed)
    o = o.expand(n, -1)
    if stateful:
        p = prior.expand(n, -1, -1)
        fn = lambda x, tau: net(x, o, p, tau)  # noqa: E731
    else:
        fn = lambda x, tau: net(x, o, tau)  # noqa: E731
    return ddpm.sample(fn, (n, prior.shape[1], W), generator=g).transpose(1, 2).numpy()


# --------------------------------------------------------------------------- cosine (Fig. 3)
def eval_cosine(task, base, dc, ddpm, n_eval, fig_dir):
    rng = np.random.default_rng(1000)
    eps = [task.sample_episode(rng) for _ in range(n_eval)]
    s0 = 2 * H
    horizon = task.T - s0
    gt = np.stack([e.actions[s0:s0 + horizon] for e in eps])
    init_prior = torch.from_numpy(np.stack([window(e.actions, s0 - H, W) for e in eps])).float().transpose(1, 2)

    res = {}
    for name, net, stateful in [("Diffusion Policy", base, False), ("Diff-Control", dc, True)]:
        traj, chunks = rollout(net, task, ddpm, eps, W, H, start=s0, horizon=horizon,
                               stateful=stateful, init_prior=init_prior, seed=1)
        err = np.sqrt(((traj - gt) ** 2).mean(axis=(1, 2)))
        res[name] = dict(rmse=float(err.mean()),
                         success_rate=float((err < 0.1).mean()),  # tracks the true cosine
                         execution_gap=execution_gap(chunks, H),
                         traj=traj, chunks=chunks)
        print(f"  [cosine] {name:17s} RMSE {err.mean():.3f}  track-rate {(err < 0.1).mean():.0%}  "
              f"exec-gap {res[name]['execution_gap']:.3f}")

    # Fig. 3 style: GT, prior window, prediction for three episodes
    fig, axes = plt.subplots(3, 2, figsize=(10, 6.5), sharex=True, sharey=True)
    t_all = np.arange(task.T)
    for r in range(3):
        e = eps[r]
        for c, name in enumerate(["Diff-Control", "Diffusion Policy"]):
            ax = axes[r, c]
            ax.plot(t_all, e.actions[:, 0], color=C_GT, lw=1, ls="--", label="ground truth")
            ax.plot(np.arange(s0 - H, s0 - H + W), init_prior[r, 0].numpy(), color=C_PRIOR, lw=3, alpha=.7,
                    label="prior window a[W$_{t-h}$]")
            ax.plot(np.arange(s0, s0 + horizon), res[name]["traj"][r, :, 0],
                    color=C_DC if name == "Diff-Control" else C_DP, lw=2, label="executed")
            for k in range(1, horizon // H):
                ax.axvline(s0 + k * H, color="k", alpha=.06)
            if r == 0:
                ax.set_title(f"{name}  (RMSE {res[name]['rmse']:.2f})")
            if r == 0 and c == 0:
                ax.legend(fontsize=7, loc="lower left")
    for ax in axes[-1]:
        ax.set_xlabel("time step")
    fig.suptitle("Cosine task (paper Fig. 3): observation = current height only.\n"
                 "Without state the policy must guess up vs. down at every replanning step.", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "cosine_rollouts.png"), dpi=130)
    plt.close(fig)

    # Fig. 9 style: 16 samples at one ambiguous state (y ~ 0, i.e. mid-swing)
    e = eps[0]
    s = s0 + int(np.argmin(np.abs(e.actions[s0:s0 + 20, 0])))
    o = torch.tensor(e.actions[s - 1]).float()[None]
    prior = torch.from_numpy(window(e.actions, s - H, W)).float().T[None]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, name, net, st, col in [(axes[0], "Diff-Control", dc, True, C_DC),
                                   (axes[1], "Diffusion Policy", base, False, C_DP)]:
        smp = sample_at_state(net, ddpm, o, prior, 16, st)
        ax.plot(np.arange(s - H, s - H + W), prior[0, 0], color=C_PRIOR, lw=3, alpha=.6, label="prior")
        ax.plot(np.arange(s, s + W), e.actions[s:s + W, 0], color=C_GT, ls="--", label="ground truth")
        for k in range(16):
            ax.plot(np.arange(s, s + W), smp[k, :, 0], color=col, alpha=.35)
        ax.set_title(f"{name}: 16 samples at the same state")
        ax.set_xlabel("time step")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "cosine_samples.png"), dpi=130)
    plt.close(fig)
    return {k: {m: v for m, v in d.items() if m not in ("traj", "chunks")} for k, d in res.items()}


# --------------------------------------------------------------------------- drum x3
def eval_drum(task, base, dc, ddpm, n_eval, fig_dir):
    rng = np.random.default_rng(2000)
    eps = [task.sample_episode(rng) for _ in range(n_eval)]
    res = {}
    for name, net, stateful in [("Diffusion Policy", base, False), ("Diff-Control", dc, True)]:
        traj, chunks = rollout(net, task, ddpm, eps, W, H, start=0, horizon=task.T, stateful=stateful, seed=1)
        hits = np.array([task.count_hits(z[:, 0]) for z in traj])
        res[name] = dict(success_rate=float((hits == 3).mean()),
                         hit_histogram={int(k): int((hits == k).sum()) for k in np.unique(hits)},
                         execution_gap=execution_gap(chunks, H), traj=traj)
        print(f"  [drum]   {name:17s} success (exactly 3 hits) {res[name]['success_rate']:.0%}  "
              f"hits {res[name]['hit_histogram']}  exec-gap {res[name]['execution_gap']:.3f}")

    fig, axes = plt.subplots(2, 1, figsize=(10, 5.5), sharex=True, sharey=True)
    for ax, name, col in [(axes[0], "Diff-Control", C_DC), (axes[1], "Diffusion Policy", C_DP)]:
        for k in range(12):
            ax.plot(res[name]["traj"][k, :, 0], color=col, alpha=.45)
        ax.axhline(-0.6, color="k", ls=":", lw=.8)
        ax.text(task.T - 1, -0.75, "drum", ha="right", fontsize=8)
        for k in range(1, task.T // H):
            ax.axvline(k * H, color="k", alpha=.06)
        ax.set_title(f"{name}: success {res[name]['success_rate']:.0%}  (hit count histogram "
                     f"{res[name]['hit_histogram']})", fontsize=10)
        ax.set_ylabel("stick height z")
    axes[1].set_xlabel("time step (vertical lines = replanning every h=12 steps)")
    fig.suptitle("Drum Beats x3: hit exactly three times, then hold still", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "drum_rollouts.png"), dpi=130)
    plt.close(fig)

    # Fig. 9 style: at the top of the stroke right after the 3rd hit, sample 16 windows
    e = eps[0]
    z = e.actions[:, 0]
    lows = [i for i in range(1, task.T - 1) if z[i] < z[i - 1] and z[i] <= z[i + 1] and z[i] < 0]
    s = min(lows[1] + 2, task.T - 1)  # just after the 2nd hit: one more hit is needed
    o = torch.tensor(e.actions[s - 1]).float()[None]
    prior = torch.from_numpy(window(e.actions, s - H, W)).float().T[None]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), sharey=True)
    for ax, name, net, st, col in [(axes[0], "Diff-Control", dc, True, C_DC),
                                   (axes[1], "Diffusion Policy", base, False, C_DP)]:
        smp = sample_at_state(net, ddpm, o, prior, 16, st)
        ax.plot(np.arange(s - H, s - H + W), prior[0, 0], color=C_PRIOR, lw=3, alpha=.6, label="prior")
        ax.plot(np.arange(s, s + W), window(e.actions, s, W)[:, 0], color=C_GT, ls="--", label="ground truth")
        for k in range(16):
            ax.plot(np.arange(s, s + W), smp[k, :, 0], color=col, alpha=.35)
        ax.set_title(f"{name}: 16 samples after the 2nd hit")
        ax.set_xlabel("time step")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "drum_samples.png"), dpi=130)
    plt.close(fig)
    return {k: {m: v for m, v in d.items() if m != "traj"} for k, d in res.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["cosine", "drum", "all"], default="all")
    ap.add_argument("--steps", type=int, default=4000, help="gradient steps per training stage")
    ap.add_argument("--demos", type=int, default=150, help="expert demonstrations per task")
    ap.add_argument("--eval", type=int, default=100, help="evaluation rollouts per method")
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    torch.manual_seed(0)
    ddpm = DDPM(50)
    fig_dir = os.path.join(args.out, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    out_json = os.path.join(args.out, "metrics.json")
    metrics = json.load(open(out_json)) if os.path.exists(out_json) else {}
    tasks = {"cosine": CosineTask(), "drum": DrumTask()}
    for name in (["cosine", "drum"] if args.task == "all" else [args.task]):
        t0 = time.time()
        task = tasks[name]
        base, dc = get_models(task, args, ddpm, os.path.join(args.out, "checkpoints"))
        fn = eval_cosine if name == "cosine" else eval_drum
        metrics[name] = fn(task, base, dc, ddpm, args.eval, fig_dir)
        print(f"[{name}] done in {time.time() - t0:.0f}s")
    json.dump(metrics, open(out_json, "w"), indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
