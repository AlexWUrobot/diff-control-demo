# Diff-Control toy demo

A small, CPU-trainable re-implementation of the main idea in

> **Diff-Control: A Stateful Diffusion-based Policy for Imitation Learning**
> Xiao Liu, Yifan Zhou, Fabian Weigend, Shubham Sonawani, Shuhei Ikemoto, Heni Ben Amor. ICRA 2024.
> [project page](https://diff-control.github.io/) · [official code](https://github.com/ir-lab/Diff-Control)

The paper uses real UR5 tasks with images and language. This repo strips that away and
keeps only the mechanism. A 1-D toy setup isolates the claim: **a diffusion policy becomes
*stateful* when a ControlNet sees the previously generated action window. That resolves
ambiguities that the current observation alone cannot.**

## The idea in one picture

```
             observation o_t ─┐
                              ▼
 noisy a[W_t] ──► [ frozen base U-Net encoder ] ──► mid ──► [ frozen decoder ] ──► ε̂
                       │ skips                       ▲             ▲  ▲
 prior a[W_{t-h}] ─► zero-conv ─► [ trainable copy of encoder+mid ]─┘             │  │
 (previously generated window)         │ skips ──────► zero-convs ─────────────────┘──┘
```

* **Base policy** π̄(a[W_t] | o): a standard Diffusion Policy (1-D temporal conv U-Net, DDPM, ε-prediction).
* **Transition model** (ControlNet): a trainable copy of the base encoder and middle blocks. It takes the
  previous action window a[W_{t-h}] as its control input. Its features enter the *frozen* decoder through
  1×1 convolutions that start at zero. So at initialisation Diff-Control is exactly the base
  policy (checked in `tests/test_model.py`), and fine-tuning learns only the temporal correction.
* Bayesian reading (paper Eq. 4): bel(a_t) ∝ p(o_t | a_t) · p(a_t | a_{t-1}) · bel(a_{t-1}).
  The base policy plays the observation model and the ControlNet plays the transition model.
* Two-stage training: (1) train the base with the DDPM loss, (2) freeze it and train the ControlNet with the same loss.
* Execution: predict W = 24 steps, execute h = 12, replan. The newly generated window becomes the next prior.

Settings taken from the official code: 50 DDPM steps, squared-cosine β schedule, ε-prediction, x₀ clipping,
EMA weights. For step 0 the prior is all zeros; otherwise it is the window shifted by h, with left edge padding.

## Toy tasks

Both tasks observe **only the current position**, so a stateless policy cannot know where it is in the motion.

| Task | Paper analogue | Ambiguity |
|---|---|---|
| **Cosine**: follow a cosine with random period (16–32) and phase | Fig. 3 | At height y the curve may be going up or down |
| **Drum ×3**: strike 3 times (random 0–8 step wait, period 6–8), then hold up | "Drum Beats" task | At the top of a stroke: has it hit 0, 1, 2 or 3 times? |

150 demonstrations per task (like the paper's 150 drum demos), 4000 gradient steps per stage, 100 test rollouts per method.

## Results

(`results/metrics.json`, CPU training ≈ 2.7 h total)

| | Cosine RMSE ↓ | Cosine execution gap ↓ | Drum success (exactly 3 hits) ↑ | Drum success, given it started ↑ | Drum execution gap ↓ |
|---|---|---|---|---|---|
| Diffusion Policy (stateless) | 0.85 | 0.161 | 10 % | 16 % (10/62) | 0.079 |
| **Diff-Control** (stateful) | **0.66** | **0.036** | **29 %** | **46 %** (29/63) | **0.026** |
| *paper, real robot, Drum ×3* | | | *24 % → 72 %* | | |

*Execution gap* is the paper's Fig. 8 consistency metric. It measures the distance between where the previous
window said the robot would be at the replanning step and where the new window actually starts.

### Cosine: consistent vs. flip-flopping trajectories
![cosine rollouts](results/figures/cosine_rollouts.png)

The stateless policy guesses up or down again at every replanning step (the kinks every 12 steps).
Diff-Control keeps the direction and stays smooth, with a 4.5× smaller execution gap. Its remaining RMSE comes mostly from
**period drift**: a 24-step window doesn't pin down the period exactly, so phase error builds up over 96 steps.

![cosine samples](results/figures/cosine_samples.png)

16 samples from the same state (compare paper Fig. 9). The base policy is bimodal (up *and* down).
Diff-Control collapses to the mode that matches the prior.

### Drum ×3: counting needs state
![drum rollouts](results/figures/drum_rollouts.png)
![drum samples](results/figures/drum_samples.png)

The stateless policy keeps drumming (4–8 hits) or stops early, because at the top of a stroke it cannot know the count.
Diff-Control's hit-count histogram peaks at exactly 3. Right after the 2nd hit (bottom figure), most Diff-Control samples
make exactly one more stroke and then hold. The stateless samples are spread over every phase: down now, up now, one or two more strokes.

### Known limitation of this toy setup

About 37 % of rollouts for **both** methods never start drumming. The `s = 0` window (all-zero prior)
is only 1/60 of the training windows. When the first window happens to "wait", the next prior is a flat line,
which in the data only occurs *after* the three hits, so the policy believes it is already done.
Oversampling start windows or training longer should fix this. It is a property of the toy dataset, not of
the method. Among rollouts that did start, Diff-Control succeeds 46 % vs. 16 %.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python run_demo.py                      # trains both tasks, writes results/ (≈2.7 h on a 16-core CPU)
python run_demo.py --task drum --steps 1000 --eval 20   # quick look
pytest -q tests
```

Checkpoints are cached in `results/checkpoints/`. Pass `--retrain` to start from scratch.

## Code map

| file | what |
|---|---|
| `diffcontrol/model.py` | `UNet1D` base policy and the `DiffControl` ControlNet wrapper (zero-convs, frozen base) |
| `diffcontrol/diffusion.py` | minimal DDPM (cosine schedule, ε-prediction, clipping) |
| `diffcontrol/tasks.py` | toy tasks and (obs, prior, target) windowing that follows the official data loader |
| `diffcontrol/policy.py` | two-stage training with EMA, receding-horizon rollout, execution-gap metric |
| `run_demo.py` | experiments and figures |

### Differences from the official implementation
* Observations are low-dimensional vectors instead of ResNet image + CLIP language features.
* Channel widths are (64, 128, 256), and there is no attention block in the middle.
* Every ControlNet → decoder path (middle block and skips) goes through a zero-initialised 1×1 conv, as described in
  the paper and in the original ControlNet. The official code adds the copied encoder's skip features directly.

## Citation
```bibtex
@inproceedings{liu2024diffcontrol,
  title     = {Diff-Control: A Stateful Diffusion-based Policy for Imitation Learning},
  author    = {Liu, Xiao and Zhou, Yifan and Weigend, Fabian and Sonawani, Shubham and Ikemoto, Shuhei and Ben Amor, Heni},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2024}
}
```
