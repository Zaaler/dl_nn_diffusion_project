# Score-Based Diffusion on an 8-Gaussian Mixture

A VP-SDE diffusion model (Song et al., 2021) trained by noise prediction on a 2D mixture of eight Gaussians. The target is simple enough that its score is known in closed form, so the learned score is compared directly with the exact one.

![Forward process](plots/1_forward_animation.gif)

- **Results and discussion:** [`RESULTS_neural_network.md`](RESULTS_neural_network.md)
- **Selected figures, in story order:** [`plots/final/`](plots/final/README.md)

## Setup

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

`schedule_layers.py` also needs `ffmpeg` on the path.

## Code

| File | What it does |
|---|---|
| `distributions.py` | The Gaussian-mixture target, the noise schedules (linear, constant, late) and the forward process. |
| `analytical.py` | Exact marginal density p_t and exact score of the noised mixture. |
| `diffusion_policy.py` | The noise-prediction MLP, training, the reverse-SDE and probability-flow-ODE samplers, sample metrics, `run_experiment` and `run_sweep`. |
| `helper_plotting.py` | Every figure. It only draws; all computation is in the other files. |
| `run_sweeps.py` | One-at-a-time sweeps of network, schedule and target settings. |
| `compare_exact.py` | Learned vs exact score for saved runs: error over time, error maps, paired samples, decode maps. |
| `exact_experiments.py` | Experiments that use the exact score as a controlled reference (robustness to score error, sampling steps, marginals along sampling). |
| `schedule_study.py` | Which of three noise schedules converges to the exact solution fastest. |
| `capacity_study.py` | Width × depth grid: how large the network must be to match the exact score. |
| `layer_analysis.py` | Which hidden units are active, and which matter, at each noise level. |
| `activation_animation.py`, `schedule_layers.py` | Animations of the hidden layers during sampling. |

Each file's docstring lists its outputs and command-line options.

## Reproducing the results

Everything is written under `plots/`, and all outputs are already in the repo. Scripts that train skip or reload finished runs where noted in their docstrings. Run in this order, since later steps load earlier runs:

```
python distributions.py          # forward-process figures           -> plots/
python diffusion_policy.py       # one baseline run                  -> plots/baseline/
python run_sweeps.py             # parameter sweeps                  -> plots/sweeps/
```

The activation runs (ReLU vs SiLU, 3 seeds, 10k and 30k steps) are the reference runs for the later steps:

```python
from diffusion_policy import run_experiment
for folder, steps in [("activation", 10000), ("activation_30k", 30000)]:
    for act in ("relu", "silu"):
        for seed in range(3):
            run_experiment(f"{folder}/{act}_seed{seed}", activation=act, seed=seed, n_train_steps=steps)
```

```
python compare_exact.py --all    # learned vs exact, every saved run -> plots/<run>/exact/
python compare_exact.py          # table for the main runs           -> plots/exact_comparison.txt
python exact_experiments.py      #                                   -> plots/exact_experiments/
python schedule_study.py         # 3 schedules x 3 seeds, 30k steps  -> plots/schedules/
python capacity_study.py         # 35 sizes x 3 seeds, 30k steps     -> plots/capacity/
python layer_analysis.py         #                                   -> plots/layers/
python layer_analysis.py --schedules
python activation_animation.py --schedules
python schedule_layers.py
```

`python capacity_study.py --quick` is a short smoke test of the training and comparison pipeline.

## Main findings

- **The baseline works.** A 3 × 128 ReLU MLP recovers all 8 modes; at 30k steps about 98% of samples land within 3σ of a blob (clean data: 98.5%).
- **The samplers are not the bottleneck.** With the exact score, both samplers match clean data, so the remaining gap comes from the learned score.
- **The training loss cannot rank models.** It sits at the unavoidable floor (0.508). The excess over the exact predictor (0.003 at 10k steps, 0.001 at 30k) does track sample quality.
- **The SDE tolerates score error better than the ODE.** Errors at mid noise (0.05 ≤ σ < 0.3) hurt samples most; errors at the very end of sampling barely matter.
- **A schedule that adds noise late converges fastest;** a constant schedule never reaches the exact solution in 30k steps.
- **Capacity:** no 1- or 2-layer network in the grid matches the exact-score samples. The smallest that does is 3 layers × 128 units (37,762 parameters); see `plots/capacity/summary.txt`.
- **The network fails at 16 blobs,** producing a smooth ring, while the exact score still resolves them.
