"""
compare_exact.py -- compare trained noise predictors against the exact score.

The exact score of the noised mixture p_t comes from analytical.py (partner's
code). This file only loads saved runs (plots/<run>/results.pt) and measures
how far the learned model is from that exact reference. Nothing is retrained.

Both are compared in noise units: the exact noise prediction is
    eps*(x, t) = -sigma_t * score(x, t) = E[eps | x_t = x],
the best possible output of the network.

What is measured (compare_run):
    1. Error over time. Per t, with x_t drawn from the true p_t, the denoising loss
       splits exactly into
           E||eps_theta - eps||^2 = E||eps* - eps||^2 + E||eps_theta - eps*||^2
                                    (floor: unavoidable)   (excess: model error)
       Also the relative score error E||s_theta - s||^2 / E||s||^2.
    2. Error map. ||eps_theta - eps*|| over a grid at several t, with p_t contours:
       where in space the learned field is wrong.
    3. Samples. Both samplers run with the learned and the exact score from the
       same x_T (and, for the SDE, the same noise draws). Reports sample_quality,
       mean log p_0 of the samples (exact density), and for each learned sample
       the distance to its exact twin and whether it reached a different blob.
    4. Decode maps. Learned vs exact noise-to-blob map; the probability under
       N(0, I) that a start decodes to a different blob, and that it is a stray
       (ends far from every blob) in one map but not the other.
    5. Loss split. Over the training distribution t ~ U[t_min, T]: the floor (loss
       of eps*, the lowest any network can reach) and the excess E||eps_theta - eps*||^2.
    6. Score error map. Top row: the noised distribution p_t; bottom row:
       ||s_theta - s|| (learned minus analytical score) on the same grid, one colour
       scale per t (the score error is the noise error divided by sigma_t, so it is
       far larger at small t). Columns run from noise to data. 5b: the same with
       samples from p_t (coloured by blob) in the top row instead of the density.
       5c: 5b with one log colour scale shared by all panels.

Outputs in plots/<run>/exact/:
    1_error_over_time.png, 2_error_map.png, 3_samples.png, 4_decode_maps.png,
    5_score_error_map.png, 5b_score_error_map_points.png,
    5c_score_error_map_shared_scale.png, comparison.pt (all metrics and curves).
    compare_runs also writes a table.

    python compare_exact.py                        # default run list (RUNS)
    python compare_exact.py activation/relu_seed0  # only these runs
    python compare_exact.py --score-map [runs...]  # only the score error maps (fast)
"""

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")   # save figures only, no windows
import matplotlib.pyplot as plt
import torch

from analytical import exact_score, marginal_pdf
from distributions import a, build_mixture, sample_data, forward_sample, sample_time, sigma
from diffusion_policy import (
    NoisePredictor, eps_to_score, reverse_sde_sample,
    probability_flow_sample, decode_map, sample_quality,
)
from helper_plotting import (
    plot_exact_error_over_time, plot_exact_error_map, plot_exact_samples,
    plot_exact_decode_maps, plot_score_error_with_density,
)

# Baseline config (ReLU, 10k steps), its 30k-step version, and the best learning rate.
RUNS = [
    "activation/relu_seed0", "activation/relu_seed1", "activation/relu_seed2",
    "activation_30k/relu_seed0", "activation_30k/relu_seed1", "activation_30k/relu_seed2",
    "sweeps/lr/lr=0.003",
]


# ---------------------------------------------------------------------------
# Loading a run and building the two noise predictors
# ---------------------------------------------------------------------------

def load_run(run_dir):
    """
    Rebuild the trained model and the mixture of a saved run.

    Raises if the config does not record the activation: such runs were saved
    before the setting existed, and loading them with the current default could
    silently use the wrong activation (activations have no weights to check).
    """
    r = torch.load(os.path.join(run_dir, "results.pt"))
    cfg = r["config"]
    if "activation" not in cfg:
        raise ValueError(f"{run_dir}: config has no 'activation'; rerun it with run_experiment")
    model = NoisePredictor(hidden_dim=cfg["hidden_dim"], n_layers=cfg["n_layers"],
                           embed_dim=cfg["embed_dim"], time_scale=cfg["time_scale"],
                           activation=cfg["activation"])
    model.load_state_dict(r["model_state"])
    model.eval()
    mixture = build_mixture(cfg["n_components"], cfg["radius"], cfg["component_std"])
    return r, model, mixture


def make_predictors(model, mixture, schedule):
    """Learned and exact eps and score functions, all (x (B,2), t (B,1)) -> (B,2)."""
    weights, means, covs = mixture

    @torch.no_grad()
    def learned_eps(x, t):
        return model(x, t)

    def exact_s(x, t):
        return exact_score(x, t, weights, means, covs, **schedule)

    def exact_eps(x, t):
        return -sigma(t, **schedule) * exact_s(x, t)

    def learned_s(x, t):
        return eps_to_score(learned_eps(x, t), t, **schedule)

    return learned_eps, exact_eps, learned_s, exact_s


# ---------------------------------------------------------------------------
# 1, 5. Error over time, and the loss floor
# ---------------------------------------------------------------------------

@torch.no_grad()
def error_over_time(learned_eps, exact_eps, mixture, schedule, *, t_min, n_times=60,
                    n_points=20000, seed=0):
    """
    Per t (log-spaced from t_min to T), with x_t drawn from p_t:
        floor(t)     = E||eps* - eps||^2         lowest possible loss at t
        excess(t)    = E||eps_theta - eps*||^2   extra loss due to the model
        loss(t)      = E||eps_theta - eps||^2    = floor + excess (up to sampling noise)
        rel_score(t) = E||s_theta - s||^2 / E||s||^2  (eps units cancel: same as
                       excess / E||eps*||^2)
    """
    g = torch.Generator().manual_seed(seed)
    weights, means, covs = mixture
    times = torch.logspace(math.log10(t_min), math.log10(schedule["t_max"]), n_times)
    out = {k: torch.empty(n_times) for k in ("floor", "excess", "loss", "rel_score")}
    for i, t_val in enumerate(times):
        x0 = sample_data(len(weights), weights, means, covs, n_points, generator=g)
        t = torch.full((n_points, 1), float(t_val))
        xt, eps = forward_sample(x0, t, **schedule, generator=g)
        e_learn, e_exact = learned_eps(xt, t), exact_eps(xt, t)
        out["floor"][i] = (e_exact - eps).pow(2).sum(1).mean()
        out["excess"][i] = (e_learn - e_exact).pow(2).sum(1).mean()
        out["loss"][i] = (e_learn - eps).pow(2).sum(1).mean()
        out["rel_score"][i] = out["excess"][i] / e_exact.pow(2).sum(1).mean()
    return {"times": times, **out}


@torch.no_grad()
def loss_split(learned_eps, exact_eps, mixture, schedule, *, t_min, n_points=200000, seed=0):
    """
    The training objective (t ~ U[t_min, T]) split into floor + excess:
        floor  = diffusion_loss of eps*: the loss of a perfect network
        excess = E||eps_theta - eps*||^2: the model's own error, averaged the way
                 training weights it. Unlike the loss it has no eps-noise in it,
                 so it separates models whose losses look identical.
    """
    g = torch.Generator().manual_seed(seed)
    weights, means, covs = mixture
    x0 = sample_data(len(weights), weights, means, covs, n_points, generator=g)
    t = sample_time(n_points, t_min, schedule["t_max"], generator=g)
    xt, eps = forward_sample(x0, t, **schedule, generator=g)
    e_learn, e_exact = learned_eps(xt, t), exact_eps(xt, t)
    return {"floor": (e_exact - eps).pow(2).sum(1).mean().item(),
            "excess": (e_learn - e_exact).pow(2).sum(1).mean().item()}


# ---------------------------------------------------------------------------
# 2. Error map
# ---------------------------------------------------------------------------

@torch.no_grad()
def error_map(learned_eps, exact_eps, mixture, schedule, times, lim=3.5, n_grid=150):
    """||eps_theta - eps*|| and the density p_t on an n_grid x n_grid grid, per t."""
    weights, means, covs = mixture
    xs = torch.linspace(-lim, lim, n_grid)
    gx, gy = torch.meshgrid(xs, xs, indexing="xy")
    pts = torch.stack([gx.flatten(), gy.flatten()], dim=1)
    err, dens = [], []
    for t_val in times:
        t = torch.full((pts.shape[0], 1), float(t_val))
        err.append((learned_eps(pts, t) - exact_eps(pts, t)).norm(dim=1).reshape(n_grid, n_grid))
        dens.append(marginal_pdf(pts, t, weights, means, covs, **schedule).reshape(n_grid, n_grid))
    return {"xs": xs, "times": list(times), "err": torch.stack(err), "density": torch.stack(dens)}


# ---------------------------------------------------------------------------
# 3. Samples, learned vs exact from the same starts
# ---------------------------------------------------------------------------

@torch.no_grad()
def sample_comparison(learned_s, exact_s, mixture, schedule, *, t_min, n_steps, n_gen,
                      component_std, seed=0):
    """
    Runs both samplers with both scores. The same seed gives every run the same
    x_T, and the SDE runs also the same noise at every step, so learned sample i
    and exact sample i are twins: any difference is due to the score alone.
    """
    weights, means, covs = mixture
    args = {"t_min": t_min, "n_steps": n_steps, **schedule}
    samples = {}
    for sampler, fn in (("sde", reverse_sde_sample), ("ode", probability_flow_sample)):
        for which, score_fn in (("learned", learned_s), ("exact", exact_s)):
            x, _, _ = fn(score_fn, n_gen, generator=torch.Generator().manual_seed(seed), **args)
            samples[f"{sampler}_{which}"] = x

    def log_p0(x):
        # float64: a far-off sample's density underflows to 0 in float32 (log = -inf)
        return torch.log(marginal_pdf(x.double(), 0.0, weights, means, covs, **schedule)).mean().item()

    data = sample_data(len(weights), weights, means, covs, n_gen,
                       generator=torch.Generator().manual_seed(seed))
    metrics = {"data": {**sample_quality(data, means, component_std), "log_p0": log_p0(data)}}
    for key, x in samples.items():
        metrics[key] = {**sample_quality(x, means, component_std), "log_p0": log_p0(x)}
    for sampler in ("sde", "ode"):
        a, b = samples[f"{sampler}_learned"], samples[f"{sampler}_exact"]
        dist = (a - b).norm(dim=1)
        metrics[f"{sampler}_twin"] = {
            "median_dist": dist.median().item(),
            "mean_dist": dist.mean().item(),
            "other_blob": (torch.cdist(a, means).argmin(1) != torch.cdist(b, means).argmin(1))
                          .float().mean().item(),
        }
    return samples, data, metrics


# ---------------------------------------------------------------------------
# One run, and a table over runs
# ---------------------------------------------------------------------------

ERROR_TIMES = (0.01, 0.05, 0.2, 0.6)


def plot_score_error(learned_s, exact_s, mixture, schedule, save_path, times=ERROR_TIMES,
                     points_path=None, shared_path=None, n_points=3000, seed=0):
    """
    Heat map of ||s_theta - s||, the learned minus the analytical score, under the
    noised distribution p_t at each t. Columns run from noise to data (largest t first).
    save_path shows p_t as a density; points_path (if given) the same figure with
    samples from p_t instead: x_t = a_t x0 + sigma_t eps, one x0 and one eps per point
    shared by all t (each panel is an exact sample from p_t, and points can be
    followed across panels). Points are coloured by the angle of their clean x0.
    shared_path (needs points_path): the points figure with one log colour scale for
    all panels, so the error sizes can be compared across t.
    """
    times = sorted(times, reverse=True)
    smap = error_map(learned_s, exact_s, mixture, schedule, times)
    sigmas = [float(sigma(torch.tensor(float(t)), **schedule)) for t in times]
    plot_score_error_with_density(smap, mixture[1], sigmas, save_path=save_path)
    if points_path is not None:
        weights, means, covs = mixture
        g = torch.Generator().manual_seed(seed)
        x0 = sample_data(len(weights), weights, means, covs, n_points, generator=g)
        eps = torch.randn(n_points, 2, generator=g)
        xt = []
        for t in times:
            tt = torch.tensor(float(t))
            xt.append(a(tt, **schedule) * x0 + sigma(tt, **schedule) * eps)
        pts = {"xt": xt, "angle": torch.atan2(x0[:, 1], x0[:, 0])}
        plot_score_error_with_density(smap, means, sigmas, save_path=points_path, points=pts)
        if shared_path is not None:
            plot_score_error_with_density(smap, means, sigmas, save_path=shared_path, points=pts,
                                          shared_scale=True)
    return smap


def score_map_run(run_name, save_dir="plots"):
    """Only the score error map for a saved run (skips sampling and decode maps)."""
    run_dir = os.path.join(save_dir, run_name)
    r, model, mixture = load_run(run_dir)
    cfg = r["config"]
    schedule = {"beta_min": cfg["beta_min"], "beta_max": cfg["beta_max"], "t_max": cfg["t_max"],
                "kind": cfg.get("noise_schedule", "linear")}
    out_dir = os.path.join(run_dir, "exact")
    os.makedirs(out_dir, exist_ok=True)
    _, _, learned_s, exact_s = make_predictors(model, mixture, schedule)
    path = os.path.join(out_dir, "5_score_error_map.png")
    points_path = os.path.join(out_dir, "5b_score_error_map_points.png")
    shared_path = os.path.join(out_dir, "5c_score_error_map_shared_scale.png")
    plot_score_error(learned_s, exact_s, mixture, schedule, path, points_path=points_path,
                     shared_path=shared_path)
    plt.close("all")
    print(f"wrote {path}, {points_path}, {shared_path}")


def compare_run(run_name, save_dir="plots", map_grid=200, error_times=ERROR_TIMES):
    """All comparisons for save_dir/run_name; writes save_dir/run_name/exact/."""
    run_dir = os.path.join(save_dir, run_name)
    r, model, mixture = load_run(run_dir)
    cfg = r["config"]
    schedule = {"beta_min": cfg["beta_min"], "beta_max": cfg["beta_max"], "t_max": cfg["t_max"],
                "kind": cfg.get("noise_schedule", "linear")}
    out_dir = os.path.join(run_dir, "exact")
    os.makedirs(out_dir, exist_ok=True)

    def out(filename):
        return os.path.join(out_dir, filename)

    print(f"=== {run_name} ===")
    learned_eps, exact_eps, learned_s, exact_s = make_predictors(model, mixture, schedule)
    means = mixture[1]

    curves = error_over_time(learned_eps, exact_eps, mixture, schedule, t_min=cfg["t_min"])
    split = loss_split(learned_eps, exact_eps, mixture, schedule, t_min=cfg["t_min"])
    plot_exact_error_over_time(curves, save_path=out("1_error_over_time.png"))

    emap = error_map(learned_eps, exact_eps, mixture, schedule, error_times)
    plot_exact_error_map(emap, means, save_path=out("2_error_map.png"))
    plot_score_error(learned_s, exact_s, mixture, schedule, out("5_score_error_map.png"),
                     times=error_times, points_path=out("5b_score_error_map_points.png"),
                     shared_path=out("5c_score_error_map_shared_scale.png"))

    samples, data, smetrics = sample_comparison(
        learned_s, exact_s, mixture, schedule, t_min=cfg["t_min"],
        n_steps=cfg["n_sample_steps"], n_gen=cfg["n_gen"],
        component_std=cfg["component_std"], seed=cfg["seed"])
    plot_exact_samples(data, samples, means, save_path=out("3_samples.png"))

    map_args = {"t_min": cfg["t_min"], "n_steps": cfg["n_sample_steps"], "n_grid": map_grid,
                **schedule}
    dmaps = {"learned": decode_map(learned_s, means, cfg["component_std"], **map_args),
             "exact": decode_map(exact_s, means, cfg["component_std"], **map_args)}
    start = dmaps["exact"]["start"]
    w = torch.exp(-0.5 * start.pow(2).sum(1))
    w = w / w.sum()
    lab_l, lab_x = dmaps["learned"]["label"].flatten(), dmaps["exact"]["label"].flatten()
    other_blob = (lab_l != lab_x) & (lab_l >= 0) & (lab_x >= 0)   # both reach a blob, not the same
    stray_diff = (lab_l < 0) != (lab_x < 0)                       # a stray in exactly one map
    disagree = {"other_blob": w[other_blob].sum().item(), "stray_diff": w[stray_diff].sum().item()}
    plot_exact_decode_maps(dmaps, means, disagree, save_path=out("4_decode_maps.png"))

    final_window = min(1000, len(r["losses"]))
    metrics = {
        "final_loss": sum(r["losses"][-final_window:]) / final_window,
        "loss_floor": split["floor"],
        "excess": split["excess"],
        "samples": smetrics,
        "decode_map": {
            "learned_stray": dmaps["learned"]["stray_share"],
            "exact_stray": dmaps["exact"]["stray_share"],
            "learned_share_min": dmaps["learned"]["noise_share"].min().item(),
            "exact_share_min": dmaps["exact"]["noise_share"].min().item(),
            "other_blob": disagree["other_blob"],
            "stray_diff": disagree["stray_diff"],
        },
    }
    torch.save({"run_name": run_name, "config": cfg, "metrics": metrics, "curves": curves},
               out("comparison.pt"))
    plt.close("all")

    m, s = metrics, smetrics
    print(f"  training loss {m['final_loss']:.4f}   floor {m['loss_floor']:.4f}"
          f"   excess E||eps_theta - eps*||^2 {m['excess']:.5f}")
    for key in ("data", "sde_learned", "sde_exact", "ode_learned", "ode_exact"):
        q = s[key]
        print(f"  {key:<12} near blob {q['near_blob']:6.1%}   blob std {q['blob_std']:.3f}"
              f"   mean log p0 {q['log_p0']:.3f}")
    for sampler in ("sde", "ode"):
        tw = s[f"{sampler}_twin"]
        print(f"  {sampler} learned vs exact twin: median dist {tw['median_dist']:.3f}"
              f"   other blob {tw['other_blob']:.1%}")
    d = metrics["decode_map"]
    print(f"  decode map: stray learned {d['learned_stray']:.1%} / exact {d['exact_stray']:.1%}"
          f"   other blob {d['other_blob']:.1%}   stray in one map only {d['stray_diff']:.1%}")
    return {"metrics": metrics, "curves": curves, "samples": samples, "dmaps": dmaps}


def compare_runs(run_names, save_dir="plots", save_path=None):
    """compare_run for each run, then one table row per run (and the exact reference)."""
    rows = []
    for name in run_names:
        m = compare_run(name, save_dir=save_dir)["metrics"]
        s = m["samples"]
        rows.append({
            "run": name, "loss": m["final_loss"], "floor": m["loss_floor"], "excess": m["excess"],
            "sde": s["sde_learned"]["near_blob"], "ode": s["ode_learned"]["near_blob"],
            "sde_x": s["sde_exact"]["near_blob"], "ode_x": s["ode_exact"]["near_blob"],
            "lp_sde": s["sde_learned"]["log_p0"], "lp_ode": s["ode_learned"]["log_p0"],
            "lp_x": s["ode_exact"]["log_p0"], "lp_data": s["data"]["log_p0"],
            "twin": s["ode_twin"]["median_dist"], "other": s["ode_twin"]["other_blob"],
            "map_blob": m["decode_map"]["other_blob"], "map_stray": m["decode_map"]["stray_diff"],
        })
    width = max(len(r["run"]) for r in rows)
    head = (f"{'run':<{width}}  {'loss':>6}  {'floor':>6}  {'excess':>7}  {'SDE near':>8}  {'ODE near':>8}  "
            f"{'exact S/O':>11}  {'logp SDE':>8}  {'logp ODE':>8}  {'logp ex':>7}  "
            f"{'logp data':>9}  {'ODE twin':>8}  {'twin blob':>9}  {'map blob':>8}  {'map stray':>9}")
    lines = [head]
    for r in rows:
        lines.append(
            f"{r['run']:<{width}}  {r['loss']:6.4f}  {r['floor']:6.4f}  {r['excess']:7.5f}  {r['sde']:8.1%}  "
            f"{r['ode']:8.1%}  {r['sde_x']:5.1%}/{r['ode_x']:5.1%}  {r['lp_sde']:8.3f}  "
            f"{r['lp_ode']:8.3f}  {r['lp_x']:7.3f}  {r['lp_data']:9.3f}  {r['twin']:8.3f}  "
            f"{r['other']:9.1%}  {r['map_blob']:8.1%}  {r['map_stray']:9.1%}")
    lines += ["",
              "floor     = training loss of the exact predictor eps* = -sigma_t * score",
              "excess    = E||eps_theta - eps*||^2 over the training t ~ U[t_min, T]; loss ~ floor + excess",
              "exact S/O = near-blob share of the exact-score SDE / ODE samples (same x_T)",
              "logp      = mean log p_0 of the samples under the true mixture density",
              "ODE twin  = median distance between learned- and exact-score ODE samples from the same x_T",
              "twin blob = share of those pairs that end at different blobs",
              "map blob  = N(0, I) probability of decoding to a different blob than the exact map",
              "map stray = N(0, I) probability of being a stray in one map but not the other"]
    print("\n".join(lines))
    if save_path is not None:
        with open(save_path, "w") as f:
            f.write("\n".join(lines) + "\n")
    return rows


def all_saved_runs(save_dir="plots"):
    """Every saved training run whose config records the activation (see load_run), sorted."""
    names = []
    for root, _, files in os.walk(save_dir):
        if "results.pt" in files:
            r = torch.load(os.path.join(root, "results.pt"))
            # Only training runs (run_experiment output), not other analyses' results.pt.
            if "model_state" in r and "activation" in r.get("config", {}):
                names.append(os.path.relpath(root, save_dir))
    return sorted(names)


if __name__ == "__main__":
    # python compare_exact.py          -> the RUNS list, table in plots/exact_comparison.txt
    # python compare_exact.py --all    -> every saved run, plots/exact_comparison_all.txt
    # python compare_exact.py a b ...  -> these runs, printed only
    # python compare_exact.py --score-map [runs]  -> only the score error maps (default: RUNS)
    args = sys.argv[1:]
    if args and args[0] == "--score-map":
        for name in args[1:] or RUNS:
            score_map_run(name)
    elif args == ["--all"]:
        compare_runs(all_saved_runs(), save_path=os.path.join("plots", "exact_comparison_all.txt"))
    elif args:
        compare_runs(args)
    else:
        compare_runs(RUNS, save_path=os.path.join("plots", "exact_comparison.txt"))
