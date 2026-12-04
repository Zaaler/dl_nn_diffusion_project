"""
activation_animation.py -- watch the network's hidden layers while it turns noise into data.

The network is an MLP (no attention): every hidden unit is a ReLU of a linear
function of the previous layer. Each frame is one moment of reverse-SDE sampling,
from sigma ~ 1 (pure noise) down to sigma = 0.0105 (data), frames evenly spaced in
log sigma. Per frame:

    top row     particles at this moment (coloured by the blob they end in);
                the network's noise prediction as arrows; the noise level so far
    middle row  per layer, how many of its 128 units are active at each point of
                the plane (ReLU > 0). Edges between colours are where units switch
                on/off: the network's piecewise-linear "cells". White dots: particles.
    bottom row  per layer, each unit's mean activation over the current particles,
                one row per unit (fixed order: sorted by the noise level where the
                unit is most active), filling in left to right as sampling proceeds.

    python activation_animation.py                 # 30k-step linear baseline
    python activation_animation.py --schedules     # also the constant and late networks

Outputs: plots/layers/animations/<name>.gif
"""

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from compare_exact import load_run
from diffusion_policy import NoisePredictor, eps_to_score, reverse_sde_sample
from distributions import build_mixture, sigma
from layer_analysis import capture
from helper_plotting import animate_layer_activations

OUT = os.path.join("plots", "layers", "animations")


@torch.no_grad()
def collect(model, sched, t_min, n_particles=3000, n_frames=80, lim=3.5, n_grid=110,
            n_steps=1000, seed=0):
    """Run the sampler once and record everything the animation needs per frame."""
    score_fn = torch.no_grad()(lambda x, t: eps_to_score(model(x, t), t, **sched))
    _, times, path = reverse_sde_sample(score_fn, n_particles, generator=torch.Generator().manual_seed(seed),
                                        return_path=True, t_min=t_min, n_steps=n_steps, **sched)
    sig_path = sigma(times, **sched)
    targets = torch.logspace(math.log10(float(sig_path[0])), math.log10(float(sig_path[-1])), n_frames)
    idx = [int((sig_path - s).abs().argmin()) for s in targets]

    xs = torch.linspace(-lim, lim, n_grid)
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    grid = torch.stack([gx.flatten(), gy.flatten()], dim=1)
    q = torch.linspace(-lim, lim, 15)
    qx, qy = torch.meshgrid(q, q, indexing="xy")
    qpts = torch.stack([qx.flatten(), qy.flatten()], dim=1)

    frames = []
    for i in idx:
        t = float(times[i])
        _, grid_acts = capture(model, grid, torch.full((len(grid), 1), t))
        _, part_acts = capture(model, path[i], torch.full((n_particles, 1), t))
        eps_q = model(qpts, torch.full((len(qpts), 1), t))
        frames.append({
            "t": t, "sigma": float(sig_path[i]), "particles": path[i],
            "active_count": [(a > 0).sum(1).reshape(n_grid, n_grid) for a in grid_acts],
            "unit_mean": [a.mean(0) for a in part_acts],
            "eps_q": eps_q,
        })
    end = path[-1]
    return {"frames": frames, "lim": lim, "qpts": qpts, "end_angle": torch.atan2(end[:, 1], end[:, 0]),
            "sigma_path": sig_path, "times": times}


def run(name, model, sched, t_min, title):
    os.makedirs(OUT, exist_ok=True)
    data = collect(model, sched, t_min)
    path = os.path.join(OUT, f"{name}.gif")
    animate_layer_activations(data, title=title, save_path=path)
    plt.close("all")
    print(f"wrote {path}")


def load_schedule_model(kind, seed=0):
    r = torch.load(os.path.join("plots", "schedules", f"{kind}_seed{seed}", "history.pt"))
    cfg = r["config"]
    model = NoisePredictor(hidden_dim=cfg["hidden_dim"], n_layers=cfg["n_layers"],
                           embed_dim=cfg["embed_dim"], time_scale=cfg["time_scale"],
                           activation=cfg["activation"])
    model.load_state_dict(r["model_state"])
    model.eval()
    sched = {"beta_min": cfg["beta_min"], "beta_max": cfg["beta_max"], "t_max": cfg["t_max"],
             "kind": kind}
    return model, sched, cfg["t_min"]


if __name__ == "__main__":
    r, model, _ = load_run(os.path.join("plots", "activation_30k", "relu_seed0"))
    cfg = r["config"]
    sched = {"beta_min": cfg["beta_min"], "beta_max": cfg["beta_max"], "t_max": cfg["t_max"],
             "kind": "linear"}
    run("baseline_linear_30k", model, sched, cfg["t_min"], "linear schedule (30k-step baseline)")
    if "--schedules" in sys.argv:
        for kind in ("constant", "late"):
            m, s, tm = load_schedule_model(kind)
            run(f"schedule_{kind}_seed0", m, s, tm, f"{kind} schedule (30k steps, seed 0)")
