# Diff-Control toy demo

**English** | [中文](#中文说明)

A small, CPU-trainable re-implementation of the main idea in

> **Diff-Control: A Stateful Diffusion-based Policy for Imitation Learning**
> Xiao Liu, Yifan Zhou, Fabian Weigend, Shubham Sonawani, Shuhei Ikemoto, Heni Ben Amor. ICRA 2024.
> [project page](https://diff-control.github.io/) · [official code](https://github.com/ir-lab/Diff-Control)

The paper uses real UR5 tasks with images and language. This repo strips that away and
keeps only the mechanism. A 1-D toy setup isolates the claim: **a diffusion policy becomes
*stateful* when a ControlNet sees the previously generated action window. That resolves
ambiguities that the current observation alone cannot.**

## The idea in one picture

![Diff-Control architecture](docs/diff_control_architecture.svg)

<sub>PNG: [docs/diff_control_architecture.png](docs/diff_control_architecture.png) · regenerate with `python docs/make_diagram.py`</sub>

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
| `docs/make_diagram.py` | architecture diagram (SVG + PNG, English + Chinese). Renders the PNG with headless Chrome, or with `cairosvg` as a fallback |

### Differences from the official implementation
* Observations are low-dimensional vectors instead of ResNet image + CLIP language features.
* Channel widths are (64, 128, 256), and there is no attention block in the middle.
* Every ControlNet → decoder path (middle block and skips) goes through a zero-initialised 1×1 conv, as described in
  the paper and in the original ControlNet. The official code adds the copied encoder's skip features directly.

---

## 中文说明

[English](#diff-control-toy-demo) | **中文**

本仓库是对以下论文核心思想的一个小规模、可在 CPU 上训练的复现：

> **Diff-Control: A Stateful Diffusion-based Policy for Imitation Learning**
> Xiao Liu, Yifan Zhou, Fabian Weigend, Shubham Sonawani, Shuhei Ikemoto, Heni Ben Amor. ICRA 2024.
> [项目主页](https://diff-control.github.io/) · [官方代码](https://github.com/ir-lab/Diff-Control)

论文在真实 UR5 机械臂上使用图像和语言指令。本仓库去掉这些部分，只保留核心机制，并用一维玩具任务单独验证论文的主张：
**当 ControlNet 能看到上一次生成的动作窗口时，扩散策略就具备了“状态”（stateful），从而消除仅凭当前观测无法消除的歧义。**

### 原理图

![Diff-Control 架构](docs/diff_control_architecture_zh.svg)

<sub>PNG：[docs/diff_control_architecture_zh.png](docs/diff_control_architecture_zh.png) · 运行 `python docs/make_diagram.py` 重新生成</sub>

* **基础策略** π̄(a[W_t] | o)：标准的 Diffusion Policy（一维时序卷积 U-Net、DDPM、预测噪声 ε）。
* **转移模型**（ControlNet）：基础策略编码器和中间层的可训练副本，输入是上一个动作窗口 a[W_{t-h}]。
  它的特征通过初始化为零的 1×1 卷积注入到**冻结的**解码器中。因此初始化时 Diff-Control 与基础策略完全相同
  （见 `tests/test_model.py`），微调只学习时间上的修正。
* 贝叶斯解释（论文公式 4）：bel(a_t) ∝ p(o_t | a_t) · p(a_t | a_{t-1}) · bel(a_{t-1})。
  基础策略相当于观测模型，ControlNet 相当于转移模型。
* 两阶段训练：(1) 用 DDPM 损失训练基础策略；(2) 冻结基础策略，用同样的损失训练 ControlNet。
* 执行方式：每次预测 W = 24 步，执行前 h = 12 步后重新规划；新生成的窗口作为下一次的先验。

与官方代码一致的设置：50 步 DDPM、squared-cosine β 调度、预测噪声 ε、x₀ 截断、EMA 权重。
第 0 步的先验为全零；其余时刻为向前平移 h 步的窗口，左侧用首个动作补齐。

### 玩具任务

两个任务的观测都**只有当前位置**，所以无状态策略无法知道自己处在动作的哪个阶段。

| 任务 | 对应论文 | 歧义 |
|---|---|---|
| **余弦**：跟踪随机周期（16–32）和相位的余弦曲线 | 图 3 | 在同一高度 y，曲线可能向上也可能向下 |
| **敲鼓 ×3**：敲 3 次（先随机等待 0–8 步，周期 6–8）后抬起保持不动 | “Drum Beats”任务 | 在敲击的最高点：已经敲了 0、1、2 还是 3 次？ |

每个任务 150 条示范（与论文敲鼓任务的 150 条相同），每个训练阶段 4000 步梯度更新，每种方法测试 100 次。

### 结果

（`results/metrics.json`，CPU 训练共约 2.7 小时）

| | 余弦 RMSE ↓ | 余弦执行间隙 ↓ | 敲鼓成功率（恰好 3 次）↑ | 敲鼓成功率（仅统计已开始敲击的）↑ | 敲鼓执行间隙 ↓ |
|---|---|---|---|---|---|
| Diffusion Policy（无状态） | 0.85 | 0.161 | 10 % | 16 %（10/62） | 0.079 |
| **Diff-Control**（有状态） | **0.66** | **0.036** | **29 %** | **46 %**（29/63） | **0.026** |
| *论文，真实机器人，敲鼓 ×3* | | | *24 % → 72 %* | | |

**执行间隙**是论文图 8 中衡量一致性的指标：上一个窗口预计机器人在重新规划时刻的位置，与新窗口实际起点之间的距离。

**余弦任务**（结果图见上方英文部分）：无状态策略在每次重新规划时都要重新猜测向上还是向下，所以每 12 步出现一个拐点。
Diff-Control 保持方向、轨迹平滑，执行间隙小 4.5 倍。它剩余的 RMSE 主要来自**周期漂移**：
24 步的窗口无法精确确定周期，96 步内相位误差逐渐累积。在同一状态下采样 16 次（对应论文图 9）时，
基础策略呈双峰分布（向上和向下都有），而 Diff-Control 收敛到与先验一致的那一个模式。

**敲鼓任务**：无状态策略在敲击最高点无法知道已敲次数，于是一直敲（4–8 次）或过早停止。
Diff-Control 的敲击次数分布峰值正好在 3。在第 2 次敲击之后采样时，大多数 Diff-Control 样本恰好再敲一次然后保持不动；
无状态策略的样本则散布在各种相位上。

### 本玩具设置的已知局限

两种方法都有约 37 % 的测试从未开始敲鼓。原因是 `s = 0` 的窗口（全零先验）只占训练窗口的 1/60。
如果第一个窗口恰好选择“等待”，下一个先验就是一条水平线，而在数据中这种情况只出现在敲完三次*之后*，
于是策略认为任务已经完成。对起始窗口过采样或延长训练应能解决这一问题。这是玩具数据集的问题，不是方法本身的问题。
在已开始敲击的测试中，Diff-Control 的成功率为 46 %，无状态策略为 16 %。

### 运行

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python run_demo.py                      # 训练两个任务并写入 results/（16 核 CPU 约 2.7 小时）
python run_demo.py --task drum --steps 1000 --eval 20   # 快速试跑
pytest -q tests
python docs/make_diagram.py             # 重新生成原理图（SVG + PNG，中英文）
```

模型权重缓存在 `results/checkpoints/`；加 `--retrain` 从头训练。

### 代码结构

| 文件 | 内容 |
|---|---|
| `diffcontrol/model.py` | `UNet1D` 基础策略和 `DiffControl` ControlNet 封装（零卷积、冻结基础模型） |
| `diffcontrol/diffusion.py` | 精简的 DDPM（cosine 调度、预测 ε、截断） |
| `diffcontrol/tasks.py` | 玩具任务，以及仿照官方数据加载器的（观测、先验、目标）窗口切分 |
| `diffcontrol/policy.py` | 带 EMA 的两阶段训练、滚动时域执行、执行间隙指标 |
| `run_demo.py` | 实验与结果图 |
| `docs/make_diagram.py` | 原理图生成（SVG + PNG，中英文） |

### 与官方实现的区别
* 观测是低维向量，而不是 ResNet 图像特征和 CLIP 语言特征。
* 通道宽度为 (64, 128, 256)，中间层没有注意力模块。
* 所有 ControlNet → 解码器的通路（中间层和跳连）都经过初始化为零的 1×1 卷积，与论文和原始 ControlNet 的描述一致；
  官方代码则把副本编码器的跳连特征直接相加。

---

## Citation
```bibtex
@inproceedings{liu2024diffcontrol,
  title     = {Diff-Control: A Stateful Diffusion-based Policy for Imitation Learning},
  author    = {Liu, Xiao and Zhou, Yifan and Weigend, Fabian and Sonawani, Shubham and Ikemoto, Shuhei and Ben Amor, Heni},
  booktitle = {IEEE International Conference on Robotics and Automation (ICRA)},
  year      = {2024}
}
```
