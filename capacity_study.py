"""
capacity_study.py -- how wide and how deep must the network be to learn the score?

Trains the noise predictor on a grid of hidden widths x depths (several seeds
each, everything else at DEFAULT_CONFIG) and compares every trained network with
the exact score (analytical.py). The training budget is the 30k-step one, so
that the remaining error is mostly capacity, not under-training.

Per network (all against the exact score, nothing against mixture parameters only):
    excess     E||eps_theta - eps*||^2 over the training t ~ U[t_min, T]: the
               model's own error (the training loss minus the unavoidable floor)
    rel_score  E||s_theta - s||^2 / E||s||^2 as a function of t
    samples    learned SDE and ODE run from the same x_T (and SDE noise draws)
               as the exact-score samplers. Reported: mean log p_0 of the samples
               (true density), near-blob share, and the share of learned/exact
               twins that end at different blobs.

"Solved" (SOLVED_TOL): for both samplers, the learned samples' mean log p_0 is
within TOL_LOGP nats of the exact-score samples' and the near-blob share within
TOL_NEAR of theirs (means over seeds). Changing the tolerances only re-runs the
analysis, not the training.

Outputs in plots/capacity/:
    runs/h<W>_l<L>_s<S>.pt  one file per trained network (resumable)
    1_heatmaps.png          width x depth maps of excess, log p_0 gap, twin mismatch
    2_vs_params.png         excess and log p_0 gap vs parameter count, one line per depth
    3_error_over_time.png   relative score error vs t: widths at fixed depth, depths at fixed width
    4_samples.png           ODE samples of every config (seed 0) next to the exact score's
    summary.txt             table (mean +- std over seeds) and the smallest solved configs

    python capacity_study.py            # train missing runs, then analyse
    python capacity_study.py --analyze  # analyse saved runs only
    python capacity_study.py --quick    # tiny smoke test in plots/capacity_quick/
"""

import math
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from analytical import exact_score, _component_values
from distributions import create_distribution, build_mixture, sigma
from diffusion_policy import (
    DEFAULT_CONFIG, NoisePredictor, train, eps_to_score,
    reverse_sde_sample, probability_flow_sample, sample_quality,
)
from compare_exact import error_over_time, loss_split
from helper_plotting import (
    plot_capacity_heatmaps, plot_capacity_vs_params, plot_capacity_error_over_time,
    plot_capacity_samples,
)

WIDTHS = [8, 16, 32, 64, 128, 256, 512]
DEPTHS = [1, 2, 3, 4, 6]
SEEDS = [0, 1, 2]
N_TRAIN_STEPS = 30000
SAMPLE_SEED = 0          # same x_T and SDE noise for every network and for the exact score
TOL_LOGP = 0.05          # nats
TOL_NEAR = 0.01          # near-blob share (1 point)
REF_DEPTH, REF_WIDTH = 3, 128   # slices shown in 3_error_over_time.png
OUT = os.path.join("plots", "capacity")


def schedule_of(cfg):
    return {"beta_min": cfg["beta_min"], "beta_max": cfg["beta_max"], "t_max": cfg["t_max"],
            "kind": cfg["noise_schedule"]}


def log_p0(x, mixture, schedule):
    """
    Mean log density of samples under the true p_0. Log-sum-exp over the
    components (analytical._component_values), so a sample far from every blob
    gets a large negative value instead of log(0) = -inf.
    """
    w, m, c = mixture
    log_comp, _ = _component_values(x.double(), 0.0, w, m, c, schedule["beta_min"],
                                    schedule["beta_max"], schedule["t_max"], schedule["kind"])
    return torch.logsumexp(log_comp, dim=0).mean().item()


def n_params(width, depth, embed_dim):
    return sum(p.numel() for p in NoisePredictor(hidden_dim=width, n_layers=depth,
                                                 embed_dim=embed_dim).parameters())


# ---------------------------------------------------------------------------
# Exact reference (computed once: it does not depend on the network)
# ---------------------------------------------------------------------------

def exact_reference(cfg, mixture, schedule):
    w, m, c = mixture

    def exact_s(x, t):
        return exact_score(x, t, w, m, c, **schedule)

    args = {"t_min": cfg["t_min"], "n_steps": cfg["n_sample_steps"], **schedule}
    ref = {}
    for name, fn in (("sde", reverse_sde_sample), ("ode", probability_flow_sample)):
        x, _, _ = fn(exact_s, cfg["n_gen"], generator=torch.Generator().manual_seed(SAMPLE_SEED), **args)
        ref[name] = {"x": x, **sample_quality(x, m, cfg["component_std"]),
                     "log_p0": log_p0(x, mixture, schedule)}
    return ref


# ---------------------------------------------------------------------------
# One network: train, then compare with the exact score
# ---------------------------------------------------------------------------

def train_and_evaluate(width, depth, seed, cfg, mixture, schedule, ref, device):
    torch.manual_seed(seed)    # same data and init order as run_experiment
    _, _, _, x0 = create_distribution(n_samples=cfg["n_samples"], n_components=cfg["n_components"],
                                      radius=cfg["radius"], component_std=cfg["component_std"])
    model = NoisePredictor(hidden_dim=width, n_layers=depth, embed_dim=cfg["embed_dim"],
                           time_scale=cfg["time_scale"], activation=cfg["activation"])
    start = time.time()
    losses = train(model, x0, t_min=cfg["t_min"], n_steps=cfg["n_train_steps"],
                   batch_size=cfg["batch_size"], lr=cfg["lr"], log_every=0, device=device,
                   **schedule)
    train_seconds = time.time() - start
    model.eval()
    w, m, c = mixture

    @torch.no_grad()
    def learned_eps(x, t):
        return model(x.to(device), t.to(device)).cpu()

    def exact_eps(x, t):   # on the GPU: the exact score over ~1.4M points is the slow part
        x, t = x.to(device), t.to(device)
        return (-sigma(t, **schedule) * exact_score(x, t, w, m, c, **schedule)).cpu()

    def learned_s(x, t):
        return eps_to_score(learned_eps(x, t), t, **schedule)

    curves = error_over_time(learned_eps, exact_eps, mixture, schedule, t_min=cfg["t_min"])
    split = loss_split(learned_eps, exact_eps, mixture, schedule, t_min=cfg["t_min"])

    args = {"t_min": cfg["t_min"], "n_steps": cfg["n_sample_steps"], **schedule}
    samplers = {}
    for name, fn in (("sde", reverse_sde_sample), ("ode", probability_flow_sample)):
        x, _, _ = fn(learned_s, cfg["n_gen"], generator=torch.Generator().manual_seed(SAMPLE_SEED), **args)
        twin = ref[name]["x"]
        samplers[name] = {
            **sample_quality(x, m, cfg["component_std"]),
            "log_p0": log_p0(x, mixture, schedule),
            "twin_median_dist": (x - twin).norm(dim=1).median().item(),
            "twin_other_blob": (torch.cdist(x, m).argmin(1) != torch.cdist(twin, m).argmin(1))
                               .float().mean().item(),
            "x": x[:2000],
        }
    window = min(1000, len(losses))
    return {
        "width": width, "depth": depth, "seed": seed,
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_seconds": train_seconds,
        "final_loss": sum(losses[-window:]) / window,
        "floor": split["floor"], "excess": split["excess"],
        "curves": {k: v for k, v in curves.items()},
        **samplers,
    }


def run_grid(widths, depths, seeds, cfg, out_dir):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    schedule = schedule_of(cfg)
    mixture = build_mixture(cfg["n_components"], cfg["radius"], cfg["component_std"])
    run_dir = os.path.join(out_dir, "runs")
    os.makedirs(run_dir, exist_ok=True)

    ref_path = os.path.join(out_dir, "exact_reference.pt")
    if os.path.exists(ref_path):
        ref = torch.load(ref_path)
    else:
        print("exact-score reference samples ...")
        ref = exact_reference(cfg, mixture, schedule)
        torch.save(ref, ref_path)

    jobs = [(wd, dp, s) for dp in depths for wd in widths for s in seeds]
    for i, (wd, dp, s) in enumerate(jobs, 1):
        path = os.path.join(run_dir, f"h{wd}_l{dp}_s{s}.pt")
        if os.path.exists(path):
            continue
        t0 = time.time()
        r = train_and_evaluate(wd, dp, s, cfg, mixture, schedule, ref, device)
        torch.save(r, path)
        print(f"[{i:>3}/{len(jobs)}] width {wd:>4} depth {dp}  seed {s}   params {r['n_params']:>7}"
              f"   excess {r['excess']:.5f}   log p0 SDE {r['sde']['log_p0']:.3f}"
              f" ODE {r['ode']['log_p0']:.3f}   ({time.time() - t0:.0f}s)", flush=True)


# ---------------------------------------------------------------------------
# Analysis over the saved runs
# ---------------------------------------------------------------------------

def _mean_std(vals):
    v = torch.tensor(vals, dtype=torch.float64)
    return v.mean().item(), (v.std().item() if len(v) > 1 else 0.0)


def aggregate(widths, depths, seeds, out_dir):
    """table[(width, depth)] = means/stds over seeds of every scalar metric, plus raw runs."""
    ref = torch.load(os.path.join(out_dir, "exact_reference.pt"))
    table = {}
    for dp in depths:
        for wd in widths:
            runs = [torch.load(os.path.join(out_dir, "runs", f"h{wd}_l{dp}_s{s}.pt"))
                    for s in seeds
                    if os.path.exists(os.path.join(out_dir, "runs", f"h{wd}_l{dp}_s{s}.pt"))]
            if not runs:
                continue
            row = {"runs": runs, "n_params": runs[0]["n_params"], "n_seeds": len(runs)}
            row["excess"] = _mean_std([r["excess"] for r in runs])
            row["final_loss"] = _mean_std([r["final_loss"] for r in runs])
            row["floor"] = runs[0]["floor"]
            for sm in ("sde", "ode"):
                row[f"{sm}_dlogp"] = _mean_std([ref[sm]["log_p0"] - r[sm]["log_p0"] for r in runs])
                row[f"{sm}_dnear"] = _mean_std([ref[sm]["near_blob"] - r[sm]["near_blob"] for r in runs])
                row[f"{sm}_near"] = _mean_std([r[sm]["near_blob"] for r in runs])
                row[f"{sm}_other"] = _mean_std([r[sm]["twin_other_blob"] for r in runs])
            # relative score error averaged over the smallest and largest noise levels
            t = runs[0]["curves"]["times"]
            for band, mask in (("small_t", t < 0.05), ("large_t", t >= 0.05)):
                row[f"rel_{band}"] = _mean_std([r["curves"]["rel_score"][mask].mean().item() for r in runs])
            row["solved"] = all(row[f"{sm}_dlogp"][0] <= TOL_LOGP and row[f"{sm}_dnear"][0] <= TOL_NEAR
                                for sm in ("sde", "ode"))
            table[(wd, dp)] = row
    return table, ref


def summary_text(table, ref, widths, depths):
    lines = [f"Exact-score samplers (same x_T): SDE log p0 {ref['sde']['log_p0']:.3f}, near "
             f"{ref['sde']['near_blob']:.1%};  ODE log p0 {ref['ode']['log_p0']:.3f}, near "
             f"{ref['ode']['near_blob']:.1%}",
             f"Solved = for SDE and ODE: log p0 gap <= {TOL_LOGP} nats and near-blob gap <= "
             f"{TOL_NEAR:.0%} (means over seeds)", ""]
    head = (f"{'width':>5} {'depth':>5} {'params':>7}  {'excess':>16}  {'dlogp SDE':>14}  "
            f"{'dlogp ODE':>14}  {'near SDE':>7} {'near ODE':>8}  {'other ODE':>9}  "
            f"{'rel t<.05':>9} {'rel t>=.05':>10}  solved")
    lines.append(head)
    for dp in depths:
        for wd in widths:
            r = table.get((wd, dp))
            if r is None:
                continue
            lines.append(
                f"{wd:>5} {dp:>5} {r['n_params']:>7}  {r['excess'][0]:.5f}+-{r['excess'][1]:.5f}  "
                f"{r['sde_dlogp'][0]:6.3f}+-{r['sde_dlogp'][1]:.3f}  {r['ode_dlogp'][0]:6.3f}+-{r['ode_dlogp'][1]:.3f}  "
                f"{r['sde_near'][0]:7.1%} {r['ode_near'][0]:8.1%}  {r['ode_other'][0]:9.1%}  "
                f"{r['rel_small_t'][0]:9.4f} {r['rel_large_t'][0]:10.4f}  {'yes' if r['solved'] else ''}")
        lines.append("")
    solved = [(r["n_params"], wd, dp) for (wd, dp), r in table.items() if r["solved"]]
    lines.append("Smallest solved width per depth:")
    for dp in depths:
        ws = sorted(wd for (wd, d), r in table.items() if d == dp and r["solved"])
        lines.append(f"  depth {dp}: " + (f"width {ws[0]}" if ws else "none in the grid"))
    if solved:
        p, wd, dp = min(solved)
        lines.append(f"Fewest parameters among solved: width {wd}, depth {dp} ({p} parameters)")
    lines += ["",
              "excess    = E||eps_theta - eps*||^2, training t ~ U[t_min, T] (mean+-std over seeds)",
              "dlogp     = mean log p0 of exact-score samples minus that of learned samples (>0: learned worse)",
              "near      = near-blob share of the learned samples",
              "other ODE = share of learned/exact ODE twins (same x_T) that end at different blobs",
              "rel       = relative score error E||s_theta - s||^2 / E||s||^2 averaged over log-spaced t"]
    return "\n".join(lines)


def analyze(widths, depths, seeds, out_dir):
    table, ref = aggregate(widths, depths, seeds, out_dir)
    mixture_means = build_mixture(DEFAULT_CONFIG["n_components"], DEFAULT_CONFIG["radius"],
                                  DEFAULT_CONFIG["component_std"])[1]
    out = lambda f: os.path.join(out_dir, f)
    tol = {"logp": TOL_LOGP, "near": TOL_NEAR}
    plot_capacity_heatmaps(table, widths, depths, tol, save_path=out("1_heatmaps.png"))
    plot_capacity_vs_params(table, widths, depths, tol, save_path=out("2_vs_params.png"))
    ref_depth = REF_DEPTH if REF_DEPTH in depths else depths[len(depths) // 2]
    ref_width = REF_WIDTH if REF_WIDTH in widths else widths[len(widths) // 2]
    plot_capacity_error_over_time(table, widths, depths, ref_depth, ref_width,
                                  save_path=out("3_error_over_time.png"))
    plot_capacity_samples(table, widths, depths, ref, mixture_means, save_path=out("4_samples.png"))
    plt.close("all")
    text = summary_text(table, ref, widths, depths)
    with open(out("summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    args = sys.argv[1:]
    cfg = {**DEFAULT_CONFIG, "n_train_steps": N_TRAIN_STEPS}
    widths, depths, seeds, out_dir = WIDTHS, DEPTHS, SEEDS, OUT
    if "--quick" in args:
        cfg.update(n_train_steps=300, n_gen=500, n_sample_steps=100)
        widths, depths, seeds, out_dir = [16, 64], [1, 2], [0, 1], OUT + "_quick"
    if "--analyze" not in args:
        run_grid(widths, depths, seeds, cfg, out_dir)
    analyze(widths, depths, seeds, out_dir)
