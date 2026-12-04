"""
exact_experiments.py -- experiments that use the exact score (analytical.py) as a
controlled reference. Nothing is trained; saved runs are loaded where needed.

    1. sweep_exact      Exact vs learned samples on the n_components and component_std
                        sweeps: is a failure the network's or the method's?
    2. robustness       Exact score plus a controlled error, SDE vs ODE: which sampler
                        tolerates score error better, and at which noise levels does
                        error matter?
    3. scatter_all      Score error vs sample quality over every saved run (needs
                        `python compare_exact.py --all` first).
    4. step_count       Sample quality vs number of sampling steps, exact and learned.
    5. marginals        Distance between the sampler's distribution at time t and the
                        exact p_t, along the whole reverse process.

Outputs: plots/exact_experiments/<n>_*.png and results.pt (all numbers).

    python exact_experiments.py            # all
    python exact_experiments.py 2 4        # only these
"""

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from analytical import exact_score, marginal_pdf
from distributions import build_mixture, sample_data, forward_sample, sigma
from diffusion_policy import (
    reverse_sde_sample, probability_flow_sample, sample_quality, eps_to_score,
)
from compare_exact import load_run
from helper_plotting import (
    plot_sweep_exact, plot_robustness, plot_error_vs_quality, plot_step_count,
    plot_marginal_distance,
)

OUT = os.path.join("plots", "exact_experiments")
SAMPLERS = (("sde", reverse_sde_sample), ("ode", probability_flow_sample))
RUN_10K = "activation/relu_seed0"
RUN_30K = "activation_30k/relu_seed0"


def schedule_of(cfg):
    return {"beta_min": cfg["beta_min"], "beta_max": cfg["beta_max"], "t_max": cfg["t_max"],
            "kind": cfg.get("noise_schedule", "linear")}


def log_p0(x, mixture, schedule):
    """Mean log density of samples under the true p_0 (float64: no underflow)."""
    w, m, c = mixture
    return torch.log(marginal_pdf(x.double(), 0.0, w, m, c, **schedule)).mean().item()


def angular_contrast(x, means):
    """
    How lumpy a ring is: density of sample angles within +-pi/(4K) of a blob's angle,
    divided by the density within +-pi/(4K) of the midpoints between blobs.
    Clean 8 blobs: very large; a smooth ring: 1.
    """
    K = means.shape[0]
    blob_ang = torch.atan2(means[:, 1], means[:, 0])
    ang = torch.atan2(x[:, 1], x[:, 0])

    def near(targets):
        d = (ang[:, None] - targets[None, :] + math.pi) % (2 * math.pi) - math.pi
        return (d.abs() < math.pi / (4 * K)).any(dim=1).float().mean()

    return (near(blob_ang) / near(blob_ang + math.pi / K).clamp_min(1e-4)).item()


def quality(x, mixture, schedule, component_std):
    q = sample_quality(x, mixture[1], component_std)
    q["spread_ratio"] = q["blob_std"] / component_std
    q["log_p0"] = log_p0(x, mixture, schedule)
    q["contrast"] = angular_contrast(x, mixture[1])
    return q


# ---------------------------------------------------------------------------
# 1. Exact vs learned on the sweeps where the model struggled
# ---------------------------------------------------------------------------

def sweep_exact(param, values):
    """For each saved sweep run: its learned samples, and exact-score samples from the same x_T."""
    rows = []
    for v in values:
        name = f"{param}={v:g}" if isinstance(v, float) else f"{param}={v}"
        r, _, mixture = load_run(os.path.join("plots", "sweeps", param, name))
        cfg = r["config"]
        sched = schedule_of(cfg)
        w, m, c = mixture
        data = sample_data(len(w), w, m, c, cfg["n_gen"],
                           generator=torch.Generator().manual_seed(cfg["seed"]))
        entry = {"value": v, "means": m, "data": data,
                 "data_q": quality(data, mixture, sched, cfg["component_std"])}
        for sampler, fn in SAMPLERS:
            x, _, _ = fn(lambda x, t: exact_score(x, t, w, m, c, **sched), cfg["n_gen"],
                         generator=torch.Generator().manual_seed(cfg["seed"]),
                         t_min=cfg["t_min"], n_steps=cfg["n_sample_steps"], **sched)
            entry[f"{sampler}_exact"] = x
            entry[f"{sampler}_learned"] = r["samples"][sampler]
            for which in ("exact", "learned"):
                entry[f"{sampler}_{which}_q"] = quality(entry[f"{sampler}_{which}"], mixture,
                                                        sched, cfg["component_std"])
        rows.append(entry)
        print(f"  {name:<22} " + "  ".join(
            f"{k} near {entry[k + '_q']['near_blob']:.1%} spread {entry[k + '_q']['spread_ratio']:.2f}"
            f" contrast {entry[k + '_q']['contrast']:.1f}"
            for k in ("ode_exact", "ode_learned", "sde_exact", "sde_learned")))
        print(f"  {'':<22} data contrast {entry['data_q']['contrast']:.1f}")
    return rows


# ---------------------------------------------------------------------------
# 2. Robustness of each sampler to a controlled score error
# ---------------------------------------------------------------------------

def random_field(seed, n_features=64, freq=1.5):
    """
    A fixed smooth random vector field g(x): R^2 -> R^2 (random Fourier features),
    scaled to RMS 1 over the square [-3, 3]^2. Does not depend on t.
    """
    g = torch.Generator().manual_seed(seed)
    W = torch.randn(n_features, 2, generator=g) * freq
    b = torch.rand(n_features, generator=g) * 2 * math.pi
    A = torch.randn(n_features, 2, generator=g)

    def raw(x):
        return torch.cos(x @ W.T + b) @ A

    probe = (torch.rand(20000, 2, generator=g) * 6 - 3)
    rms = raw(probe).pow(2).sum(1).mean().sqrt()
    return lambda x: raw(x) / rms


def perturbed_score(mixture, sched, kind, delta, field=None, band=None):
    """
    Exact score with an error added in noise units (as the network makes errors):
        eps_hat = eps* + err,   score_hat = -eps_hat / sigma_t
        kind "scale": err = delta * eps*          (over/under-confident by delta)
        kind "field": err = delta * g(x)          (fixed smooth random field, RMS delta)
    band = (sigma_lo, sigma_hi): add the error only where sigma_t is in the band.
    """
    w, m, c = mixture

    def score(x, t):
        s = exact_score(x, t, w, m, c, **sched)
        sig = sigma(t, **sched)
        eps = -sig * s
        err = delta * eps if kind == "scale" else delta * field(x)
        if band is not None:
            err = err * ((sig >= band[0]) & (sig < band[1])).float()
        return -(eps + err) / sig

    return score


def robustness(n=5000, n_fields=3):
    r, _, mixture = load_run(os.path.join("plots", RUN_10K))
    cfg = r["config"]
    sched = schedule_of(cfg)
    args = {"t_min": cfg["t_min"], "n_steps": cfg["n_sample_steps"], **sched}
    std = cfg["component_std"]

    def run(score_fn, seed=0):
        out = {}
        for sampler, fn in SAMPLERS:
            x, _, _ = fn(score_fn, n, generator=torch.Generator().manual_seed(seed), **args)
            out[sampler] = x
        return out

    base = run(perturbed_score(mixture, sched, "scale", 0.0))

    def metrics(samples):
        res = {}
        for sampler in ("sde", "ode"):
            q = quality(samples[sampler], mixture, sched, std)
            q["twin"] = (samples[sampler] - base[sampler]).norm(dim=1).median().item()
            res[sampler] = q
        return res

    fields = [random_field(100 + i) for i in range(n_fields)]
    results = {"scale": {}, "field": {}, "band": {}}
    for delta in (-0.4, -0.2, -0.1, -0.05, 0.0, 0.05, 0.1, 0.2, 0.4):
        results["scale"][delta] = metrics(run(perturbed_score(mixture, sched, "scale", delta)))
        print(f"  scale {delta:+.2f}: " + "  ".join(
            f"{s} logp {results['scale'][delta][s]['log_p0']:.3f} spread "
            f"{results['scale'][delta][s]['spread_ratio']:.2f}" for s in ("sde", "ode")))
    for delta in (0.0, 0.025, 0.05, 0.1, 0.2, 0.4):
        per_field = [metrics(run(perturbed_score(mixture, sched, "field", delta, field=f)))
                     for f in fields]
        results["field"][delta] = per_field
        print(f"  field {delta:.3f}: " + "  ".join(
            f"{s} logp {sum(p[s]['log_p0'] for p in per_field) / n_fields:.3f} near "
            f"{sum(p[s]['near_blob'] for p in per_field) / n_fields:.1%}" for s in ("sde", "ode")))
    bands = {"σ < 0.05": (0.0, 0.05), "0.05 ≤ σ < 0.3": (0.05, 0.3), "σ ≥ 0.3": (0.3, 1.1),
             "all σ": (0.0, 1.1)}
    for label, band in bands.items():
        per_field = [metrics(run(perturbed_score(mixture, sched, "field", 0.2, field=f,
                                                 band=band))) for f in fields]
        results["band"][label] = per_field
        print(f"  band {label:<16}: " + "  ".join(
            f"{s} logp {sum(p[s]['log_p0'] for p in per_field) / n_fields:.3f}"
            for s in ("sde", "ode")))

    # Same bands with a systematic error: score 10% too weak (blobs blur) or too strong.
    for delta in (-0.1, 0.1):
        results[f"band_scale_{delta:+g}"] = {}
        for label, band in bands.items():
            m_ = metrics(run(perturbed_score(mixture, sched, "scale", delta, band=band)))
            results[f"band_scale_{delta:+g}"][label] = [m_]
            print(f"  scale {delta:+g} in band {label:<16}: " + "  ".join(
                f"{s} spread {m_[s]['spread_ratio']:.2f} logp {m_[s]['log_p0']:.3f}" for s in ("sde", "ode")))

    # The trained networks' actual error in the same units, for reference on the x axis.
    ref = {}
    for run_name in (RUN_10K, RUN_30K):
        m = torch.load(os.path.join("plots", run_name, "exact", "comparison.pt"))["metrics"]
        ref[run_name] = math.sqrt(m["excess"])
    results["network_rms_error"] = ref
    results["exact_logp"] = {s: quality(base[s], mixture, sched, std)["log_p0"] for s in ("sde", "ode")}
    results["data_logp"] = log_p0(sample_data(len(mixture[0]), *mixture, n,
                                              generator=torch.Generator().manual_seed(1)),
                                  mixture, sched)
    return results


# ---------------------------------------------------------------------------
# 3. Score error vs sample quality over every saved run
# ---------------------------------------------------------------------------

def scatter_all(save_dir="plots"):
    rows = []
    for root, _, files in os.walk(save_dir):
        if "comparison.pt" in files and root.endswith(os.sep + "exact") and "final" not in root:
            c = torch.load(os.path.join(root, "comparison.pt"))
            run = c["run_name"]
            group = run.split("/")[1] if run.startswith("sweeps/") else run.split("/")[0]
            s = c["metrics"]["samples"]
            rows.append({
                "run": run, "group": group, "excess": c["metrics"]["excess"],
                "sde_gap": s["sde_exact"]["log_p0"] - s["sde_learned"]["log_p0"],
                "ode_gap": s["ode_exact"]["log_p0"] - s["ode_learned"]["log_p0"],
                "sde_near_gap": s["sde_exact"]["near_blob"] - s["sde_learned"]["near_blob"],
                "ode_near_gap": s["ode_exact"]["near_blob"] - s["ode_learned"]["near_blob"],
                "ode_twin": s["ode_twin"]["median_dist"],
            })
    rows.sort(key=lambda r: r["run"])
    ex = torch.tensor([math.log(r["excess"]) for r in rows])
    out = {"rows": rows}
    for key in ("sde_gap", "ode_gap", "ode_twin"):
        y = torch.tensor([r[key] for r in rows])
        y = torch.log(y.clamp_min(1e-4)) if key == "ode_twin" else y
        rank = lambda v: v.argsort().argsort().double()
        out[f"spearman_{key}"] = torch.corrcoef(torch.stack([rank(ex), rank(y)]))[0, 1].item()
        print(f"  Spearman(log excess, {key}) = {out[f'spearman_{key}']:.2f}  over {len(rows)} runs")
    return out


# ---------------------------------------------------------------------------
# 4. Number of sampling steps
# ---------------------------------------------------------------------------

def step_count(steps=(10, 20, 50, 100, 200, 500, 1000, 2000), n=5000):
    scores = {}
    mixture = sched = cfg = None
    for label, run_name in (("learned, 10k steps", RUN_10K), ("learned, 30k steps", RUN_30K)):
        r, model, mixture = load_run(os.path.join("plots", run_name))
        cfg = r["config"]
        sched = schedule_of(cfg)
        scores[label] = (lambda mdl, sc: torch.no_grad()(
            lambda x, t: eps_to_score(mdl(x, t), t, **sc)))(model, sched)
    w, m, c = mixture
    scores = {"exact": lambda x, t: exact_score(x, t, w, m, c, **sched), **scores}
    results = {label: {s: [] for s, _ in SAMPLERS} for label in scores}
    for label, score_fn in scores.items():
        for sampler, fn in SAMPLERS:
            for k in steps:
                x, _, _ = fn(score_fn, n, generator=torch.Generator().manual_seed(0),
                             t_min=cfg["t_min"], n_steps=k, **sched)
                results[label][sampler].append(quality(x, mixture, sched, cfg["component_std"]))
            print(f"  {label:<20} {sampler}: logp " + " ".join(
                f"{q['log_p0']:.2f}" for q in results[label][sampler]))
    return {"steps": list(steps), "results": results,
            "data_logp": log_p0(sample_data(len(w), w, m, c, n,
                                            generator=torch.Generator().manual_seed(1)),
                                mixture, sched)}


# ---------------------------------------------------------------------------
# 5. Marginals along the reverse process
# ---------------------------------------------------------------------------

def tv_to_exact(x, t, mixture, sched, lim=4.0, n_bins=80, sub=3):
    """
    Total-variation distance between the histogram of x and the exact p_t on an
    n_bins x n_bins grid over [-lim, lim]^2 (mass outside the grid counted as one cell).
    Cell probabilities: p_t averaged over sub x sub points per cell, times the area.
    """
    w, m, c = mixture
    edges = torch.linspace(-lim, lim, n_bins + 1)
    h = edges[1] - edges[0]
    offs = (torch.arange(sub) + 0.5) / sub * h
    cx = (edges[:-1, None] + offs[None, :]).flatten()
    gx, gy = torch.meshgrid(cx, cx, indexing="xy")
    pts = torch.stack([gx.flatten(), gy.flatten()], dim=1).double()
    dens = marginal_pdf(pts, t, w, m, c, **sched).reshape(n_bins * sub, n_bins * sub)
    p = dens.reshape(n_bins, sub, n_bins, sub).mean(dim=(1, 3)) * h * h
    p_out = (1 - p.sum()).clamp_min(0)
    q = torch.histogramdd(x.double(), bins=[edges.double(), edges.double()]).hist / len(x)
    q_out = 1 - q.sum()
    return 0.5 * ((q - p.T).abs().sum() + (q_out - p_out).abs()).item()


def marginals(n=20000, n_times=13):
    r, model, mixture = load_run(os.path.join("plots", RUN_10K))
    _, model30, _ = load_run(os.path.join("plots", RUN_30K))
    cfg = r["config"]
    sched = schedule_of(cfg)
    w, m, c = mixture
    targets = torch.logspace(math.log10(cfg["t_min"]), 0, n_times)
    scores = {
        "exact": lambda x, t: exact_score(x, t, w, m, c, **sched),
        "learned, 10k steps": torch.no_grad()(lambda x, t: eps_to_score(model(x, t), t, **sched)),
        "learned, 30k steps": torch.no_grad()(lambda x, t: eps_to_score(model30(x, t), t, **sched)),
    }
    results = {}
    times_used = None
    for label, score_fn in scores.items():
        for sampler, fn in SAMPLERS:
            _, times, path = fn(score_fn, n, generator=torch.Generator().manual_seed(0),
                                return_path=True, t_min=cfg["t_min"],
                                n_steps=cfg["n_sample_steps"], **sched)
            idx = [int((times - tt).abs().argmin()) for tt in targets]
            times_used = times[idx]
            results[(label, sampler)] = [tv_to_exact(path[i], float(times[i]), mixture, sched)
                                         for i in idx]
            print(f"  {label:<20} {sampler}: TV " + " ".join(f"{v:.3f}" for v in results[(label, sampler)]))
            del path
    g = torch.Generator().manual_seed(5)
    floor = []
    for tt in times_used:
        x0 = sample_data(len(w), w, m, c, n, generator=g)
        xt, _ = forward_sample(x0, torch.full((n, 1), float(tt)), **sched, generator=g)
        floor.append(tv_to_exact(xt, float(tt), mixture, sched))
    print("  forward samples (noise floor): TV " + " ".join(f"{v:.3f}" for v in floor))
    return {"times": times_used, "tv": results, "floor": floor, "n": n}


# ---------------------------------------------------------------------------

def main(which):
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, "results.pt")
    saved = torch.load(path) if os.path.exists(path) else {}

    def out(f):
        return os.path.join(OUT, f)

    if "1" in which:
        print("1. exact vs learned on the hard sweeps")
        saved["sweep_n_components"] = sweep_exact("n_components", [4, 8, 16, 32])
        saved["sweep_component_std"] = sweep_exact("component_std", [0.05, 0.1, 0.2])
        plot_sweep_exact("n_components", saved["sweep_n_components"],
                         save_path=out("1a_exact_vs_learned_n_components.png"))
        plot_sweep_exact("component_std", saved["sweep_component_std"],
                         save_path=out("1b_exact_vs_learned_component_std.png"))
    if "2" in which:
        print("2. robustness to score error")
        saved["robustness"] = robustness()
        plot_robustness(saved["robustness"], save_path=out("2_robustness_sde_vs_ode.png"))
    if "3" in which:
        print("3. score error vs sample quality, all runs")
        saved["scatter"] = scatter_all()
        plot_error_vs_quality(saved["scatter"], save_path=out("3_error_vs_quality.png"))
    if "4" in which:
        print("4. number of sampling steps")
        saved["steps"] = step_count()
        plot_step_count(saved["steps"], save_path=out("4_sampling_steps.png"))
    if "5" in which:
        print("5. marginals along the reverse process")
        saved["marginals"] = marginals()
        plot_marginal_distance(saved["marginals"], save_path=out("5_marginals_over_time.png"))
    torch.save(saved, path)
    plt.close("all")


if __name__ == "__main__":
    main(sys.argv[1:] or ["1", "2", "3", "4", "5"])
