"""
run_sweeps.py -- one-at-a-time parameter sweeps of the diffusion model.

Each sweep varies one setting (everything else at DEFAULT_CONFIG) and writes
plots/sweeps/<setting>/ with per-value run folders plus comparison figures:
compare_samples.png, compare_metrics.png, compare_decode_maps.png,
compare_loss.png and summary.txt.

    python run_sweeps.py                 # all sweeps
    python run_sweeps.py lr beta_max     # only these

To rebuild the comparison figures without retraining (e.g. after changing a
plot), call run_sweep(..., rerun=False).
"""

import sys

import matplotlib

matplotlib.use("Agg")   # save figures only, no windows

from diffusion_policy import run_sweep

SWEEPS = {
    # ---- Network ----
    "time_scale":    [2.0, 4.0, 16.0, 64.0],
    "n_layers":      [1, 2, 3, 5],
    "hidden_dim":    [32, 64, 128, 256],
    "lr":            [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    # ---- Noise schedule ----
    "beta_max":      [2.0, 5.0, 10.0, 20.0, 50.0],
    "t_min":         [1e-4, 1e-3, 1e-2, 5e-2],
    # ---- Target distribution ----
    "component_std": [0.05, 0.1, 0.2],
    "n_components":  [4, 8, 16, 32],
}

if __name__ == "__main__":
    chosen = sys.argv[1:] or list(SWEEPS)
    for param in chosen:
        run_sweep(param, SWEEPS[param])
