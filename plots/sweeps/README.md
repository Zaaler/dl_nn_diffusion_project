# Parameter sweeps

Each folder varies one setting; everything else is at `DEFAULT_CONFIG`
(ReLU, 128 x 3 network, 10k steps, lr 1e-3, beta 0.1 -> 20, t_min 1e-3).
One seed per value. Seed-to-seed spread is about 1 point of near-blob share,
so smaller differences are noise.

Regenerate with `python run_sweeps.py [setting ...]`.

## What is in each folder

| File | Shows |
|---|---|
| `compare_metrics.png` | Start here: every metric against the setting, default shaded |
| `compare_samples.png` | SDE (top) and ODE (bottom) samples per value |
| `compare_decode_maps.png` | Which noise decodes to which blob, per value |
| `compare_loss.png` | Training curves overlaid |
| `summary.txt` | The numbers |
| `<setting>=<value>/` | Full per-run plots and `results.pt` |

## Findings (near-blob share: SDE / ODE; clean data = 98.5%)

| Setting | Values | Result |
|---|---|---|
| `lr` | 1e-4 ... 1e-2 | **Largest effect.** 1e-4: 70.7 / 70.2%. Best is **3e-3: 97.2 / 97.5%**, stray 2.4%. The default 1e-3 (95.9 / 95.5%) is under-trained at 10k steps. 1e-2 is still fine. |
| `n_layers` | 1, 2, 3, 5 | 1 layer fails (72.1 / 68.4%). Gains flatten after 3; 5 layers: 97.2 / 96.5%. |
| `hidden_dim` | 32 ... 256 | 32 is too small (79.5 / 77.5%). 256: 97.0 / 96.6%. |
| `time_scale` | 2, 4, 16, 64 | **No meaningful effect** (95.9-97.2% SDE, within seed noise). |
| `beta_max` | 2 ... 50 | **Smaller is better**, steadily: 2 gives 98.0 / 96.7% with blob spread at the true value. Starting the sampler from N(0, I) when p_T is not quite N(0, I) did no visible harm here; a smaller beta_max leaves more of the time range at low noise, where accuracy matters. 50 gives ragged decode-map borders. Loss is not comparable across values. |
| `t_min` | 1e-4 ... 5e-2 | 1e-4 to 1e-2 are the same. 5e-2 stops too early: blobs too wide (0.275 vs predicted 0.261), 88.9 / 88.1%. No instability at 1e-4. |
| `component_std` | 0.05, 0.1, 0.2 | Sharper blobs are harder: spread / true std grows from 1.07 to **1.26 (SDE) / 1.54 (ODE)** at 0.05. The ODE suffers more. Near-blob share stays flat because its threshold scales with the std. |
| `n_components` | 4 ... 32 | **The near-blob metric breaks down here.** At 16 the data is a lumpy ring (2.9x more points at blob angles than between them) but samples are a smooth ring (1.0x): the model does not resolve the 16 blobs, yet scores 98.9%. At 32 the data itself is a smooth ring. Judge this sweep from `compare_samples.png`. |
