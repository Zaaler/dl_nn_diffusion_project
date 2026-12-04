# Final figures

Copies of the most informative plots, in the order they tell the story. The
originals (and every other plot) stay in their run folders; the source of each
is listed below. "10k" = `activation/relu_seed0` (baseline config: ReLU,
lr 1e-3, 10k steps); "30k" = `activation_30k/relu_seed0` (same, 30k steps).

## 1. The problem: noising the data

| File | Source | What it shows |
|---|---|---|
| `01_forward_process.png` | `plots/2_forward_snapshots.png` | 8 blobs on a circle dissolve into N(0, I) by t = 1. Colour = blob of origin. |
| `02_noise_schedule.png` | `plots/3_noise_schedule.png` | β(t), signal a_t and noise σ_t. Signal and noise are equal at t ≈ 0.26. Supporting figure. |

## 2. The network learns to reverse it

| File | Source | What it shows |
|---|---|---|
| `03_noise_prediction_untrained.png` | 30k | Before training: a nearly uniform field, magnitude ~0.1. |
| `04_noise_prediction_trained.png` | 30k | After training: at small t the arrows point to the nearest blob. At t = 1 the field pulls toward the centre. |
| `05_reverse_process_sde_vs_ode.png` | 30k | Both samplers turn noise into the 8 blobs. Colour = final blob: the ODE commits each point to a blob from t = 1 (wedges), while the SDE stays mixed until t ≈ 0.3. |
| `06_reverse_paths_sde_vs_ode.png` | 30k | Single trajectories: jagged SDE paths vs smooth ODE paths. Most motion happens for t < 0.4. |

## 3. What matters in training

| File | Source | What it shows |
|---|---|---|
| `07_sweep_learning_rate.png` | `sweeps/lr/` | The largest effect: near-blob share goes from 70% to 97%. Also shows the training loss flattening while the samples still differ. |
| `08_sweep_beta_max.png` | `sweeps/beta_max/` | A smaller β_max is better, and blob spread reaches the true value at 2. The loss falls as β_max rises (opposite to quality), because the loss is not comparable across schedules. |
| `09_sweep_n_components_failure.png` | `sweeps/n_components/` | The failure case: at 16 blobs the model produces a smooth ring, yet the near-blob metric reports 98.9%. |

## 4. Comparison with the exact score (`analytical.py`)

| File | Source | What it shows |
|---|---|---|
| `10_exact_error_over_time.png` | 10k, `exact/` | The training loss is almost entirely the unavoidable floor. The model's own error is tiny on average, but larger than the true score itself at t ≈ 0.001. |
| `11_exact_error_map.png` | 10k, `exact/` | The learned field is accurate where noised data lies and wrong in the empty centre and between blobs. |
| `12_exact_vs_learned_samples.png` | 10k, `exact/` | Exact-score samples match the data. Learned samples from the same starts land about 0.015 away, with a few strays. |
| `13_exact_vs_learned_decode_map.png` | 10k, `exact/` | The learned and exact noise-to-blob maps nearly coincide. They differ mainly at the outer edge (strays). |
| `exact_comparison_table.txt` | `plots/exact_comparison.txt` | Numbers for all 7 runs. |

`animations/`: GIFs for slides. `forward_process.gif` and `reverse_process.gif` (30k baseline) show the particles. `layers_linear.gif`, `layers_constant.gif` and `layers_late.gif` show the hidden layers while sampling (see `activation_animation.py`): active-unit maps over the plane, and each unit's activation as sampling runs.

## 5. Experiments with the exact score (`exact_experiments.py`)

| File | Source | What it shows |
|---|---|---|
| `14_exact_vs_learned_n_components.png` | `exact_experiments/1a_…` | With the exact score, 16 blobs come out as 16 lumps (contrast 2.9, data 2.7). The network gives a smooth ring (1.0), so the failure is the network's. |
| `15_exact_vs_learned_component_std.png` | `exact_experiments/1b_…` | The same for sharp blobs: exact spread ×1.01, learned ×1.26 (SDE) / ×1.53 (ODE). |
| `16_robustness_sde_vs_ode.png` | `exact_experiments/2_…` | Exact score plus a controlled error. The SDE tolerates error far better. Errors near the end of sampling barely matter; errors at the start hurt only the ODE. |
| `17_marginals_along_sampling.png` | `exact_experiments/5_…` | Distance to the exact p_t along the reverse process. The learned SDE drifts and then returns; the learned ODE drifts and stays off. |
| `18_sampling_steps.png` | `exact_experiments/4_…` | Exact ODE converges in ~50 steps, exact SDE in ~200. The learned models stop improving at ~100–200 steps. |
| `19_error_vs_quality.png` | `exact_experiments/3_…` | Score error against sample quality across all 45 trained models: rank correlation 0.69–0.70. |
| `exact_comparison_all_runs.txt` | `plots/exact_comparison_all.txt` | Exact-comparison numbers for all 45 models. |

## 6. Noise schedules (`schedule_study.py`)

| File | Source | What it shows |
|---|---|---|
| `20_noise_schedules.png` | `schedules/1_…` | Linear, constant and late β(t), all with the same total noise; dots mark the matched stopping points. |
| `21_schedule_convergence.png` | `schedules/2_…` | Metrics vs training step, 3 seeds. Late converges fastest; constant lags. |
| `22_schedule_learning_order.png` | `schedules/3_…` | Score error by noise level over training. High noise is learned first; constant never learns low noise. |
| `23_schedule_final_samples.png` | `schedules/4_…` | Final samples per schedule, exact and learned. |
| `schedule_summary.txt` | `schedules/summary.txt` | Numbers per seed, including steps to converge. |

## 7. Inside the network (`layer_analysis.py`, 30k-step baseline)

| File | Source | What it shows |
|---|---|---|
| `24_layers_activity.png` | `layers/…/1_activity.png` | Units sorted by the noise level where they fire. Similarity blocks show separate low-, mid- and high-noise regimes. |
| `25_layers_time_coding.png` | `layers/…/2_time_coding.png` | Noise level is decodable from every layer (R² 0.997 → 0.89); deeper units code mostly for position. |
| `26_layers_ablation.png` | `layers/…/3_ablation.png` | Removing single units: layer 2 carries about half the damage at every noise level, despite 43 dead units. |
| `27_layers_by_schedule.png` | `layers/schedules/compare_schedules.png` | The same analysis for all three schedules. The constant network uses the same layer-2 units at every σ < 0.4 and leans on layer 2 alone; the late network spreads the work over all layers. |
