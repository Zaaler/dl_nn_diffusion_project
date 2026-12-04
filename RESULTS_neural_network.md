# Learned Diffusion Model: Results

## Setup

**Target.** 8 isotropic Gaussians (std 0.2) evenly spaced on a circle of radius 2.

**Forward process.** VP-SDE with linear β from 0.1 to 20 over t ∈ [0, 1].

**Network.** An MLP ε_θ(x_t, t) predicts the noise added to x_t:
- 3 hidden layers of 128 units, ReLU.
- Time enters through 32 fixed random Fourier features (frequency scale 16).
- Loss: MSE on ε, with t ~ U[0.001, 1].
- Training: Adam, learning rate 1e-3 with cosine decay, 10k steps, batch 512.
- Score estimate: score = −ε_θ / σ_t.

**Sampling.** 5,000 points are decoded from N(0, I) with 1,000 Euler steps, stopping at t = 0.001, using two samplers:
- **Reverse SDE** (Euler–Maruyama): stochastic.
- **Probability-flow ODE** (Euler): deterministic.

**Metrics.**
- **Near-blob share:** fraction of samples within 3σ of a blob centre. Clean data scores 98.5%.
- **Blob spread:** spread of samples around their nearest centre, ideally 0.200.
- **Decode map:** the ODE is run from a 200 × 200 grid of starting points, and each start is weighted by its N(0, I) density. This gives each blob's share of the noise (ideal 1/8) and the *stray* share, meaning starts that end far from every blob.

## Baseline behaviour

- **All 8 modes are recovered with balanced shares.** Over 3 seeds, 95.9–96.8% of SDE samples and 95.0–95.5% of ODE samples land near a blob.
- **The errors are a few percent of strays** between neighbouring blobs, plus blobs about 7% too wide.
- **The learned field is accurate only where noised data actually goes.** At small t, it points the wrong way in the empty centre of the ring, which training never visits.
- **The two samplers settle a point's blob at different times.** The ODE fixes each point's blob at t = 1, so noise space splits into 8 wedges. The SDE leaves it open until t ≈ 0.3.
- **The SDE is consistently slightly better.** Its injected noise lets particles recover from score errors, whereas the ODE carries them through to the end.

Figures: `plots/baseline/`.

## Activation (3 seeds each)

| | SiLU, 10k steps | ReLU, 10k steps | SiLU, 30k steps | ReLU, 30k steps |
|---|---|---|---|---|
| Near blob, SDE / ODE | 93.9 / 93.7% | 96.3 / 95.3% | 97.4 / 96.5% | 98.0 / 97.8% |
| Stray share | 5.8% | 4.6% | 3.1% | 2.2% |

ReLU learns faster, and longer training closes most of the gap, but ReLU stays ahead even at 30k steps. The kinks of a piecewise-linear field caused no visible artefacts.

**The loss doesn't rank these models.** At 30k steps, the final losses fall within seed noise (0.509–0.511), yet the samples differ. Sample quality depends on accuracy at small t, which the uniformly weighted loss barely reflects.

## Parameter sweeps (one seed; seed-to-seed spread ≈ 1 point)

| Setting | Effect on near-blob share (SDE / ODE) |
|---|---|
| Learning rate | **Largest effect.** 1e-4: 70.7 / 70.2%. Best at **3e-3: 97.2 / 97.5%**. The default 1e-3 is under-trained at 10k steps. |
| Depth | 1 layer fails (72.1 / 68.4%). Gains flatten after 3 layers. |
| Width | 32 is too small (79.5 / 77.5%). 256 reaches 97.0 / 96.6%. |
| Time-embedding scale | No measurable effect between 2 and 64. |
| β_max | Smaller is better, steadily. At β_max = 2: 98.0 / 96.7%, with blob spread at the true value. At 50, the decode-map borders become ragged. |
| t_min | No effect from 1e-4 to 1e-2. At 5e-2, sampling stops too early: blob spread is 0.275 (0.261 predicted) and the share drops to 88.9 / 88.1%. |
| Blob std | Sharper blobs are harder. At std 0.05, spread is 1.26× the true value for the SDE and 1.54× for the ODE. |
| Number of blobs | The model cannot resolve 16 blobs: the data has lumps (2.9× more points at blob angles than between them) but the samples form a smooth ring (1.0×). |

**The β_max result contradicts the expected "prior mismatch" failure.** At β_max = 2, the forward process ends far from N(0, I) (a_T = 0.59), yet sampling from N(0, I) still gave the best results. A likely reason: a gentler schedule leaves more of the time range at low noise, where the score must be most precise.

## Limitations

- **The sweeps use one seed each,** so differences under about 1 point are not meaningful.
- **The near-blob metric saturates when blobs overlap,** as at 16 and 32 blobs, where it reported about 99% for a model that failed. That case was judged visually and by the angular density ratio instead.
- **Losses are not comparable across β_max or t_min,** because those settings change the lowest achievable loss.
- **The learning-rate and width conclusions are tied to the 10k-step budget.**
- **The metrics above measure agreement with the mixture's parameters,** not with the true distribution. The next section compares against the exact score and density instead.

## Comparison with the exact score

The exact score of each noised marginal p_t comes from `analytical.py`. Everything below is from `compare_exact.py`, which loads saved runs without retraining. It writes figures to `plots/<run>/exact/` and the table to `plots/exact_comparison.txt`. The learned and exact models are compared in noise units, where the exact noise prediction is ε* = −σ_t · score.

Each learned-score sampler is paired with an exact-score sampler that starts from the same x_T. The SDE pair also shares every noise draw, so any difference between paired samples comes from the score alone.

| Run (ReLU) | Excess E‖ε_θ − ε*‖² | Near blob, SDE / ODE | Mean log p₀, SDE / ODE | Decode map: other blob / stray in one map only |
|---|---|---|---|---|
| 10k steps, 3 seeds | 0.0030–0.0031 | 95.9–96.8 / 95.0–95.5% | −1.90 to −1.81 / −1.85 to −1.83 | 0.5–1.3% / 4.0–4.3% |
| 30k steps, 3 seeds | 0.0010–0.0013 | 97.6–98.3 / 97.7–97.8% | −1.78 to −1.73 / −1.72 to −1.71 | 1.0–1.4% / 2.2–2.5% |
| lr 3e-3, 10k steps | 0.0023 | 97.2 / 97.5% | −1.82 / −1.74 | 3.1% / 2.5% |
| **Exact score** | 0 | 98.8–98.9 / 98.7–98.9% | −1.71 to −1.70 | — |
| Clean data | — | 98.5–98.9% | −1.72 to −1.71 | — |

- **The samplers are not the bottleneck.** With the exact score, both samplers (1,000 Euler steps, stopping at t = 0.001) match clean data on every metric. Blob spread is 0.203 for the SDE and 0.200 for the ODE. So all of the gap to the data comes from the learned score.
- **The excess error ranks the models that the loss could not.** Every run's training loss sits near the floor of 0.508, which is the loss of the exact predictor. The excess is 0.003 at 10k steps and 0.001 at 30k steps, and this ordering matches sample quality. The training loss can't show the difference because its minibatch noise (about ±0.002) is as large as the excess.
- **The relative error is largest at small t, but that is not where it does damage.** Compared with the size of the true score, the error is about 10⁻³ for t > 0.3, about 10⁻² near t = 0.05, and above 1 at t = 0.001 (`1_error_over_time.png`). At small t the true ε* is tiny (≈ σ_t/0.04 · ‖x − μ‖), so even a small absolute error dominates. The robustness experiment below shows that errors confined to σ < 0.05 barely change the samples, because β is small there and each step moves particles very little. The wide blobs come from the smaller error at mid noise (0.05 ≤ σ < 0.3).
- **The field is only accurate where noised data lies.** At t = 0.01 and 0.05, the error map (`2_error_map.png`) is near zero inside the 0.1% density contour around each blob. It is large in the empty centre and between blobs. These empty regions are where the strays sit in the sample plots.
- **Paired samples barely differ.** The median distance between a learned sample and its exact pair is 0.011–0.021 for both samplers, which is a tenth of a blob's std. 2–4% of ODE pairs end at different blobs.
- **Decode maps:** the learned wedges almost match the exact ones (0.5–1.4% of the noise reaches a different blob). Most of the disagreement is at the outer edge, where the learned map turns 2–4% more of the noise into strays than the exact map does (the exact map's own stray share is 1.3%). At lr 3e-3 the wedge boundaries are 3.1% off, even though its near-blob share is higher than at 1e-3. So higher sample quality does not guarantee a correct mapping from noise to blobs.
- **Log-likelihood under the true density** gives the same ranking as the excess error. Unlike near-blob share, it should not saturate when blobs overlap, so it is a candidate metric for the 16- and 32-blob sweeps (not yet run there).

Figures: `plots/activation*/relu_seed*/exact/`, `plots/sweeps/lr/lr=0.003/exact/`. `plots/baseline/` was saved before the activation setting existed, so it is skipped.

## Experiments with the exact score as a controlled reference

`exact_experiments.py`, figures in `plots/exact_experiments/`. Nothing is retrained; the exact score is used either as a reference sampler or with deliberately added errors.

### Are the hard cases the network's fault? (`1a_…`, `1b_…`)

Yes, in every case. With the exact score, both samplers reproduce the data even where the network fails:

| Case | Exact score, SDE / ODE | Learned, SDE / ODE |
|---|---|---|
| 16 blobs: angular contrast (data 2.7) | 2.9 / 2.7 | 1.0 / 0.9 (a smooth ring) |
| Blob std 0.05: spread ÷ true std | 1.02 / 1.01 | 1.26 / 1.53 |
| Blob std 0.1: spread ÷ true std | 1.02 / 1.00 | 1.15 / 1.23 |

The 16-blob failure therefore comes from the network not resolving the 16 lumps, not from the method or the samplers. (At 32 blobs the data itself is a smooth ring, contrast 1.0, so there is nothing to resolve. The spread metric reads 0.8 there for every sampler, exact included, because overlapping blobs break the nearest-centre assignment.)

### Which sampler tolerates score error better? (`2_robustness_sde_vs_ode.png`)

The exact score is given a controlled error in noise units, the units the network makes errors in: a smooth random field of size δ, or a score scaled by (1 + δ).

- **The SDE is much more robust.** With a random-field error of δ = 0.4, the SDE keeps 95.9% of samples near a blob and the ODE 88.4%. Its samples also stay 3–6× closer to the error-free ones at every δ. With a score 10% too weak, SDE blobs widen by 11% and ODE blobs by 46%.
- **Where in the reverse process the error sits matters more than its size.** A score 10% too weak in only one band of noise levels widens the blobs as follows:

  | Band | SDE | ODE |
  |---|---|---|
  | σ < 0.05 (end of sampling) | +2% | +0% |
  | 0.05 ≤ σ < 0.3 | +9% | +6% |
  | σ ≥ 0.3 (start of sampling) | +3% | **+37%** |

  Errors near the end of sampling barely matter for either sampler, because β is small there and each step moves particles very little. Errors at the start hurt the ODE badly and the SDE hardly at all: the SDE's injected noise erases early mistakes, while the ODE carries them to the end. Mid-noise errors hurt both.
- **This explains the main SDE-vs-ODE result.** The SDE's advantage with the learned score comes from its noise correcting errors made early in sampling.
- The trained networks' errors (RMS 0.055 at 10k steps, 0.033 at 30k) sit at the low end of the tested range, where both samplers are still close to exact. This is consistent with both reaching 95–98%.

### Does score error predict sample quality across all models? (`3_error_vs_quality.png`)

All 45 saved models (activation runs and every sweep) were compared with the exact score (`compare_exact.py --all`, table in `plots/exact_comparison_all.txt`).

- **Yes, fairly well.** The rank correlation between excess error E‖ε_θ − ε*‖² and the log p₀ gap to the exact-score sampler is ρ = 0.69 (SDE) and 0.70 (ODE). For the distance between paired ODE samples it is weaker, ρ = 0.47. The training loss cannot do this ranking at all.
- **The outliers are informative.** Sharp-blob runs (`component_std` 0.05 and 0.1) have a much larger quality gap than their error suggests: the same error costs more when the target is sharper. The `beta_max` runs sit lower. Their excess is measured under their own noise schedule, so it is not fully comparable with the others.

### How many sampling steps are needed? (`4_sampling_steps.png`)

- **With the exact score, the ODE converges in about 50 steps; the SDE needs about 200.** At 10–50 steps the SDE's blobs are *too narrow*, so its mean log p₀ is misleadingly *higher* than the data's. This is a case where log-likelihood rewards a wrong answer; blob spread shows it correctly.
- **With the learned score, quality stops improving at about 100–200 steps.** Beyond that the score error, not the step count, limits quality. The 1,000 steps used everywhere are more than enough for the linear schedule (but not for the constant schedule, see below).

### Do the samplers follow the exact marginals on the way? (`5_marginals_over_time.png`)

This plots the total-variation distance between the particle cloud at time t and the exact p_t along the whole reverse process, with true samples of p_t as the noise floor (20,000 particles).

- **The exact-score samplers stay on the floor the whole way.** Both follow the true marginals, as theory says they should.
- **The learned ODE leaves the floor around t ≈ 0.3 and never comes back.** It ends 0.04–0.06 above the floor.
- **The learned SDE also drifts at mid t but returns.** At 30k steps it ends only 0.007 above the floor. This shows the SDE's self-correction directly, on the network's real errors rather than on artificial ones.

## Noise schedules: which converges to the exact solution fastest?

`schedule_study.py`, figures in `plots/schedules/`. Three schedules add the same total noise, B(T) = 10.05, and differ only in *when* it is added: **linear** (the default, β 0.1 → 20), **constant** (β = 10.05: noise early) and **late** (β = 0.1 + 39.8 t³: noise late). Each sampler stops where σ_t = 0.0105, the linear schedule's value at t = 0.001. Same network, optimiser, data and 30k steps; 3 seeds each. Every checkpoint is compared with the exact score of its own schedule (`analytical.py` now takes a `kind=` keyword, default linear).

| Schedule | Near blob at 30k, SDE / ODE | Blob spread (true 0.200) | Steps until log p₀ is within 0.05 of exact |
|---|---|---|---|
| Late | 98.4–98.9 / 98.0–98.2% | 0.198–0.202 | **15k–25k** |
| Linear | 98.0–98.3 / 96.9–97.8% | 0.202–0.206 | 25k |
| Constant | 95.9–96.2 / 92.5–93.8% | 0.209–0.236 | never |

- **Late converges fastest and ends best.** It leads from about step 2,000 on every metric (`2_convergence.png`), and its score error at low noise is the lowest throughout.
- **The schedules differ at low and mid noise.** All three learn the high-noise score in the first few thousand steps. The low-noise score improves slowly for linear and late and hardly at all for constant (`3_learning_order.png`). The reason is how much training each noise level gets. t is drawn uniformly, so the share of training at low noise (σ < 0.1) is about 9% for late, 3% for linear and 0.1% for constant. Constant also packs all of that noise range into t < 0.001, where the time embedding can barely tell times apart.
- **The difference that matters is at mid noise.** At the end of training, the relative score error at 0.05 ≤ σ < 0.3 (seed mean) is 0.0068 for late, 0.0104 for linear and 0.0468 for constant. The robustness experiment shows this band is where errors hurt samples most, so the sample-quality ranking follows from it. The schedules differ even more at σ < 0.05 (0.91 / 0.95 / 12.2), but errors there have little effect on the samples.
- **Part of the constant schedule's deficit is the sampler, not the network.** With uniform time steps, the constant schedule covers σ = 0.10 → 0.01 in a single Euler step, so even the *exact* score gives blobs that are too narrow (SDE, spread 0.189) or too wide (ODE, 0.207). With 10,000 steps the exact sampler is correct again (0.200 / 0.198). The trained constant-schedule networks still trail at 10,000 steps (ODE near blob 94–95% vs 97–98%), so a real learning deficit remains. A schedule therefore needs both enough training at low noise and sampling steps placed where σ changes.
- **Practical result:** for this problem, a schedule that adds noise late is the best of the three. It spends more of the training and sampling budget at low and mid noise, where the score is hardest to learn; the mid-noise part is what improves the samples.

## Inside the network: which units work at which noise level?

`layer_analysis.py`, figures in `plots/layers/`. The network is an MLP: 3 hidden ReLU layers of 128 units. Time enters only at the input, so every layer runs at every step. The analysis asks which *units* are active, and which ones matter, at each noise level. Each network is probed at 20 noise levels σ from 0.0105 to 1, using 2,000 points from the true p_t at each level and the exact score as reference. Three measurements:
- **Activity:** which units fire at each noise level, and how much the active set at one level overlaps with another.
- **Time coding:** the share of each unit's variation that comes from the noise level, and a linear probe that reads log σ out of each layer.
- **Single-unit ablation:** remove one unit at a time and measure the increase in score error at each noise level.

### The baseline network (`plots/layers/activation_30k_relu_seed0/`)

- **The network splits into noise-level regimes.** Within a layer, the set of active units stays almost the same across low noise (σ < 0.05), shifts across 0.1–0.3, and changes again near σ = 1 (`1_activity.png`, bottom row). In layer 2, the active set at σ = 0.2 overlaps only about 55–65% with the one at σ = 0.9. Some units fire only at low noise and others only at high noise. In effect the MLP has learned partly separate sub-networks for different stages of denoising.
- **Time is read in early and gradually mixed with position.** Noise level can be read out almost perfectly from layer 1 (linear-probe R² = 0.997), less so from layer 3 (0.89–0.96 across seeds). A group of layer-1 units responds mostly to time; deeper units respond mostly to position (`2_time_coding.png`).
- **The middle layer does the most work.** Layer 2 accounts for about 51–54% of the single-unit ablation damage at every noise level, layers 1 and 3 for 22–27% each (seed means). That holds even though 25–43 of layer 2's 128 units never activate after 30k steps. Dead units grow with training (6 in layer 2 at 10k steps, 43 at 30k for seed 0), since ReLU units that switch off stay off. The network still improves, so width is not the bottleneck at 128, consistent with the width sweep.

### How the noise schedule changes the network (`plots/layers/schedules/compare_schedules.png`)

The same analysis on the 30k-step networks from the schedule study, 3 seeds each:

| | Linear | Constant | Late |
|---|---|---|---|
| Damage share, layer 1 / 2 / 3 (σ < 0.05) | 22 / 51 / 27% | 16 / **80** / 4% | 22 / 40 / **38**% |
| Layer-2 overlap between σ = 0.01 and σ = 0.2 | 0.61–0.80 | **0.96–0.99** | 0.69–0.73 |
| Probe R² for log σ, layer 1 | 0.997–0.998 | **0.91–0.93** | 0.998–0.999 |
| Total ablation damage (sum over units and levels) | 580–1,030 | **1,490–2,430** | 680–800 |

- **The constant-schedule network cannot tell low and mid noise apart.** Its layer 2 uses the same units at every level from σ = 0.01 to about 0.4 (overlap 0.96–0.99, one uniform block in the figure), and noise level is harder to read out of every layer. This is the internal picture of the problem found earlier. Under the constant schedule all of σ < 0.1 falls inside t < 0.001, where the time embedding gives nearly identical inputs. The network never learns separate low- and mid-noise behaviour, and its score error there stays high.
- **It also concentrates the work in one layer.** Under the constant schedule layer 2 carries 70–80% of the damage and layer 3 is barely used (4–9%). The network is fragile: removing single units does 2–3× more total damage than in the other networks.
- **The late schedule spreads the work across the network.** Layer 3 carries 32–38% of the damage (vs 22–27% for linear), and layer 2 has the fewest dead units (19–25 vs 25–43). The low/mid/high-noise regimes are as distinct as under linear. The schedule that converges fastest is also the one that makes the most even use of the network.
- **Caveat:** single-unit ablation misses redundancy (two units that can stand in for each other both look unimportant), so these numbers are lower bounds on how much each layer matters.

### Animations (`plots/layers/animations/`)

`baseline_linear_30k.gif`, `schedule_constant_seed0.gif` and `schedule_late_seed0.gif` show the hidden layers while the reverse SDE turns noise into data (frames evenly spaced in log σ, from 1 down to 0.0105). Each GIF has three rows:
- **Top:** the particles, the network's output as arrows, and how far sampling has progressed.
- **Middle:** for each layer, how many of its units are active at each point of the plane. The polygon-shaped regions are the ReLU network's linear pieces; watch them reorganise around the blobs as the noise drops.
- **Bottom:** for each layer, every unit's mean activation over the particles, filling in as sampling runs. Units take over from each other in a diagonal hand-off as σ falls. Layer 3 of the baseline has a block of units that is on only at mid noise.
- **What to look for when comparing schedules:** under the constant schedule, every layer's bottom raster turns into flat horizontal stripes once σ falls below about 0.1. The units stop changing for the rest of sampling, because the network cannot tell those noise levels apart. In the baseline, layer 1 keeps handing off to new units down to σ ≈ 0.02.
