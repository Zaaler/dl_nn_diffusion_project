"""
layer_analysis.py -- which parts of the trained network work at which noise level?

The network is an MLP: [x, TimeEmbedding(t)] -> 3 x (Linear -> ReLU, 128 units) -> Linear.
Time enters only at the input, so every layer runs at every t. The question is
therefore which UNITS are used, and which matter, at which noise level.

Evaluation set: 20 noise levels sigma (log-spaced 0.0105 .. 0.999), 2000 points
x_t ~ p_t at each,
with the exact noise prediction eps* = -sigma_t * score (analytical.exact_score).

    1. activity      fraction of points on which each ReLU unit is active, per t;
                     and the similarity of the layer's activity pattern between times
    2. time_coding   per unit, the share of its activation variance explained by t
                     (between-time variance / total variance); and a linear probe
                     predicting log sigma_t from each layer's activations
    3. ablation      zero one unit at a time and measure the increase in relative
                     score error E||s_abl - s||^2 / E||s||^2 at each t (vs exact score).
                     Summed per layer: which layer matters at which noise level.

Outputs in plots/layers/<run>/: 1_activity.png, 2_time_coding.png, 3_ablation.png,
results.pt. With --schedules: the same for each network of schedule_study.py, in
plots/layers/schedules/, plus compare_schedules.png (how the schedule changes
which layers and units do the work).

    python layer_analysis.py                          # activation_30k/relu_seed0
    python layer_analysis.py activation/relu_seed0    # another run
"""

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from analytical import exact_score
from distributions import build_mixture, sample_data, forward_sample, sigma
from compare_exact import load_run
from diffusion_policy import NoisePredictor
from schedule_study import t_for_sigma
from helper_plotting import (
    plot_layer_activity, plot_layer_time_coding, plot_layer_ablation, plot_layer_schedules,
)


SIGMA_LEVELS = torch.logspace(math.log10(0.0105), math.log10(0.999), 20)


def build_eval_set(mixture, sched, n_per=2000, seed=7):
    """
    2000 points x_t ~ p_t at each of 20 noise levels sigma (log-spaced 0.0105 .. 0.999),
    with the exact eps*. Levels are set by sigma, not t, so networks trained with
    different schedules are probed at the same noise levels.
    """
    w, m, c = mixture
    g = torch.Generator().manual_seed(seed)
    times = torch.tensor([t_for_sigma(float(s), sched["kind"]) for s in SIGMA_LEVELS])
    xs, ts, eps_star = [], [], []
    for tt in times:
        t = torch.full((n_per, 1), float(tt))
        x0 = sample_data(len(w), w, m, c, n_per, generator=g)
        xt, _ = forward_sample(x0, t, **sched, generator=g)
        xs.append(xt)
        ts.append(t)
        eps_star.append(-sigma(t, **sched) * exact_score(xt, t, w, m, c, **sched))
    return {"times": times, "x": torch.cat(xs), "t": torch.cat(ts),
            "eps_star": torch.cat(eps_star), "n_per": n_per}


def relu_layers(model):
    return [mod for mod in model.net if isinstance(mod, nn.ReLU)]


@torch.no_grad()
def capture(model, x, t):
    """Forward pass that also returns each hidden layer's post-ReLU activations."""
    acts = []
    hooks = [layer.register_forward_hook(lambda _m, _i, out: acts.append(out))
             for layer in relu_layers(model)]
    eps = model(x, t)
    for h in hooks:
        h.remove()
    return eps, acts


def per_time(values, n_times, n_per):
    """(n_times * n_per, ...) -> (n_times, n_per, ...)"""
    return values.reshape(n_times, n_per, *values.shape[1:])


@torch.no_grad()
def rel_error_per_time(eps, ev):
    T = len(ev["times"])
    d = per_time((eps - ev["eps_star"]).pow(2).sum(1), T, ev["n_per"]).mean(1)
    norm = per_time(ev["eps_star"].pow(2).sum(1), T, ev["n_per"]).mean(1)
    return d / norm   # noise units; equals the relative score error (sigma cancels)


def activity(acts, ev):
    T = len(ev["times"])
    out = []
    for a in acts:
        active = per_time((a > 0).float(), T, ev["n_per"]).mean(1)       # (T, units)
        unit = active / active.norm(dim=1, keepdim=True).clamp_min(1e-8)
        out.append({"active": active.T, "similarity": unit @ unit.T})   # (units, T), (T, T)
    return out


def time_coding(acts, ev, sched):
    T = len(ev["times"])
    log_sig = torch.log(sigma(ev["t"], **sched)).flatten()
    out = []
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(log_sig), generator=g)
    train_idx, test_idx = perm[: len(perm) // 2], perm[len(perm) // 2:]
    for a in acts:
        by_t = per_time(a, T, ev["n_per"])
        total = a.var(dim=0)
        between = by_t.mean(1).var(dim=0)
        ratio = torch.where(total > 1e-10, between / total, torch.full_like(total, float("nan")))
        # Ridge regression probe: log sigma_t from the layer's activations.
        X = torch.cat([a, torch.ones(len(a), 1)], dim=1).double()
        y = log_sig.double()
        A = X[train_idx]
        coef = torch.linalg.solve(A.T @ A + 1e-3 * torch.eye(X.shape[1], dtype=X.dtype),
                                  A.T @ y[train_idx])
        pred = X[test_idx] @ coef
        r2 = 1 - (pred - y[test_idx]).pow(2).sum() / (y[test_idx] - y[test_idx].mean()).pow(2).sum()
        out.append({"time_share": ratio, "probe_r2": r2.item(),
                    "dead": (total <= 1e-10).sum().item()})
    return out


@torch.no_grad()
def ablation(model, ev, base_err):
    """Zero one unit at a time; increase in relative score error at each t."""
    out = []
    for layer in relu_layers(model):
        n_units = None
        rows = []
        mask = {}

        def hook(_m, _i, o):
            if mask:
                o = o.clone()
                o[:, mask["u"]] = 0
            return o

        h = layer.register_forward_hook(hook)
        # number of units from one forward
        _, acts = capture(model, ev["x"][:2], ev["t"][:2])
        n_units = acts[0].shape[1]
        for u in range(n_units):
            mask["u"] = u
            rows.append(rel_error_per_time(model(ev["x"], ev["t"]), ev) - base_err)
        mask.clear()
        h.remove()
        out.append(torch.stack(rows))      # (units, T)
    return out


def analyse_model(model, mixture, sched, label, out_dir, plots=True):
    """All three analyses for one trained model; results.pt and figures in out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    ev = build_eval_set(mixture, sched)
    eps, acts = capture(model, ev["x"], ev["t"])
    base_err = rel_error_per_time(eps, ev)
    act = activity(acts, ev)
    coding = time_coding(acts, ev, sched)
    abl = ablation(model, ev, base_err)
    sig = sigma(ev["times"], **sched)

    print(f"=== {label} ===")
    for l, (a, c, d) in enumerate(zip(act, coding, abl)):
        share = torch.nan_to_num(c["time_share"], nan=0.0)
        imp = d.clamp_min(0)
        print(f"  layer {l + 1}: dead units {c['dead']:3d}   mean active "
              f"{a['active'].mean():.2f}   median time-share {share[share > 0].median():.2f}   "
              f"probe R^2 (log sigma) {c['probe_r2']:.3f}   ablation damage: "
              f"sigma<0.05 {imp[:, sig < 0.05].sum():.3f}, 0.05-0.3 "
              f"{imp[:, (sig >= 0.05) & (sig < 0.3)].sum():.3f}, >=0.3 {imp[:, sig >= 0.3].sum():.4f}")
    res = {"run": label, "times": ev["times"], "sigma": sig, "base_err": base_err,
           "activity": act, "coding": coding, "ablation": abl}
    torch.save(res, os.path.join(out_dir, "results.pt"))
    if plots:
        plot_layer_activity(res, save_path=os.path.join(out_dir, "1_activity.png"))
        plot_layer_time_coding(res, save_path=os.path.join(out_dir, "2_time_coding.png"))
        plot_layer_ablation(res, save_path=os.path.join(out_dir, "3_ablation.png"))
        plt.close("all")
    return res


def analyse(run_name):
    """A run saved by run_experiment (plots/<run_name>/results.pt)."""
    r, model, mixture = load_run(os.path.join("plots", run_name))
    cfg = r["config"]
    sched = {"beta_min": cfg["beta_min"], "beta_max": cfg["beta_max"], "t_max": cfg["t_max"],
             "kind": cfg.get("noise_schedule", "linear")}
    return analyse_model(model, mixture, sched, run_name,
                         os.path.join("plots", "layers", run_name.replace("/", "_")))


def analyse_schedules(seeds=(0, 1, 2)):
    """
    The final (30k-step) networks of schedule_study.py, one per schedule and seed.
    Writes plots/layers/schedules/<kind>_seed<k>/ and the comparison figure
    plots/layers/schedules/compare_schedules.png.
    """
    out = os.path.join("plots", "layers", "schedules")
    results = {}
    for kind in ("linear", "constant", "late"):
        results[kind] = []
        for seed in seeds:
            r = torch.load(os.path.join("plots", "schedules", f"{kind}_seed{seed}", "history.pt"))
            cfg = r["config"]
            model = NoisePredictor(hidden_dim=cfg["hidden_dim"], n_layers=cfg["n_layers"],
                                   embed_dim=cfg["embed_dim"], time_scale=cfg["time_scale"],
                                   activation=cfg["activation"])
            model.load_state_dict(r["model_state"])
            model.eval()
            mixture = build_mixture(cfg["n_components"], cfg["radius"], cfg["component_std"])
            sched = {"beta_min": cfg["beta_min"], "beta_max": cfg["beta_max"],
                     "t_max": cfg["t_max"], "kind": kind}
            results[kind].append(analyse_model(model, mixture, sched, f"{kind} seed {seed}",
                                               os.path.join(out, f"{kind}_seed{seed}"),
                                               plots=(seed == 0)))
    plot_layer_schedules(results, save_path=os.path.join(out, "compare_schedules.png"))
    plt.close("all")
    return results


if __name__ == "__main__":
    # python layer_analysis.py               -> activation_30k/relu_seed0
    # python layer_analysis.py run1 run2     -> these runs
    # python layer_analysis.py --schedules   -> the schedule-study networks + comparison
    args = sys.argv[1:]
    if args == ["--schedules"]:
        analyse_schedules()
    else:
        for name in args or ["activation_30k/relu_seed0"]:
            analyse(name)
