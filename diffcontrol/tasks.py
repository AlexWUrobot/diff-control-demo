"""Toy tasks that isolate the property Diff-Control is about: the observation alone is
ambiguous, but the previously generated action window resolves the ambiguity.

Both tasks give the policy only the *current position* as observation (think: a camera
that sees where the end-effector is, but not where it has been).

* CosineTask  - paper Fig. 3. At a given height y the trajectory can go up or down.
* DrumTask    - paper "Drum Beats x3". Hit the drum exactly 3 times, then stop and hold.
                At the top of a stroke a stateless policy cannot tell whether it has hit
                0, 1, 2 or 3 times.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Episode:
    actions: np.ndarray  # [T, dim_a] in [-1, 1]
    a_pre: np.ndarray    # pose before t=0 (observation for the very first window)


class Task:
    name = "task"
    dim_a = 1
    dim_obs = 1
    T = 96

    def sample_episode(self, rng: np.random.Generator) -> Episode:
        raise NotImplementedError

    def obs(self, pose: np.ndarray) -> np.ndarray:
        return pose.copy()


class CosineTask(Task):
    name = "cosine"
    T = 24 + 96

    def sample_episode(self, rng):
        period = rng.uniform(16, 32)
        phase = rng.uniform(0, 2 * np.pi)
        t = np.arange(-1, self.T)
        y = 0.9 * np.cos(2 * np.pi * t / period + phase)
        return Episode(actions=y[1:, None].astype(np.float32), a_pre=y[:1].astype(np.float32))


class DrumTask(Task):
    name = "drum"
    T = 72
    UP, DOWN = 0.9, -0.9

    def sample_episode(self, rng):
        wait = rng.integers(0, 9)          # idle steps before the first stroke
        period = rng.uniform(6, 8)         # stroke period (steps)
        t = np.arange(self.T, dtype=np.float64)
        z = np.full(self.T, self.UP)
        hitting = (t >= wait) & (t < wait + 3 * period)
        z[hitting] = self.DOWN + (self.UP - self.DOWN) * 0.5 * (1 + np.cos(2 * np.pi * (t[hitting] - wait) / period))
        return Episode(actions=z[:, None].astype(np.float32), a_pre=np.array([self.UP], np.float32))

    @staticmethod
    def count_hits(z: np.ndarray, low=-0.6, high=0.3) -> int:
        """Count strokes with hysteresis: a hit = going below `low` after having been above `high`."""
        hits, armed = 0, True
        for v in z:
            if armed and v < low:
                hits, armed = hits + 1, False
            elif not armed and v > high:
                armed = True
        return hits


def window(arr: np.ndarray, start: int, W: int) -> np.ndarray:
    """arr[start:start+W] with edge padding on both sides (first / last value)."""
    idx = np.clip(np.arange(start, start + W), 0, len(arr) - 1)
    return arr[idx]


def make_dataset(task: Task, n_demos: int, W: int, h: int, seed: int = 0):
    """All (obs, prior, target) training windows from n_demos expert demonstrations.

    Following the official data loader: the prior for window s is the action window that
    started h steps earlier, a[s-h : s-h+W] (left-padded with a[0]); for s == 0 there is no
    previous window and the prior is all zeros (a "start" token).
    """
    rng = np.random.default_rng(seed)
    obs, prior, target = [], [], []
    for _ in range(n_demos):
        ep = task.sample_episode(rng)
        A = ep.actions
        for s in range(0, task.T - h):
            pose = ep.a_pre if s == 0 else A[s - 1]
            obs.append(task.obs(pose))
            prior.append(np.zeros((W, task.dim_a), np.float32) if s == 0 else window(A, s - h, W))
            target.append(window(A, s, W))
    to_t = lambda x: torch.from_numpy(np.stack(x)).float()  # noqa: E731
    # actions are stored [N, W, D]; networks use [N, D, W]
    return to_t(obs), to_t(prior).transpose(1, 2), to_t(target).transpose(1, 2)
