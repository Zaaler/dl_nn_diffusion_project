"""
schedule_study.py -- which noise schedule converges to the exact solution fastest?

Three schedules (distributions.SCHEDULE_KINDS), all adding the same total noise
B(T) = 10.05, so they end at the same a_T and differ only in WHEN noise is added:
    linear   : beta 0.1 -> 20 (the project default)
    constant : beta = 10.05 throughout (most noise early)
    late     : beta = 0.1 + 39.8 t^3 (most noise late)

Fairness: every schedule stops sampling (and starts training times) at the t_min
where sigma_t equals the linear schedule's sigma(1e-3) = 0.0105, so all samplers
end at the same noise level. Same network, optimiser, data and steps otherwise.

Each (schedule, seed) trains for 30k steps. At 19 checkpoints (dense early) it is
compared with the exact score of ITS OWN schedule (analytical.exact_score):
    rel_err[level]  relative score error E||s_theta - s||^2 / E||s||^2 at 16 noise
                    levels sigma (log-spaced 0.0105 .. 1); comparing at equal sigma,
                    not equal t, puts the three schedules on one axis
    sde / ode       samples from fixed x_T (and fixed SDE noise): near_blob,
                    blob_std, mean log p_0, and the median distance to the exact-score
                    sample from the same start ("twin" distance)
The exact-score sampler of each schedule is the reference for "converged".

Outputs in plots/schedules/:
    <kind>_seed<k>/history.pt          checkpoints, final model, config
    1_schedules.png                    beta(t), sigma(t) of the three schedules
    2_convergence.png                  metrics vs training step, mean and range over seeds
    3_learning_order.png               rel. score error over (noise level, step)
    4_final_samples.png                exact vs learned samples per schedule
    summary.txt                        final metrics and steps-to-converge

    python schedule_study.py           # train what is missing, then plot
    python schedule_study.py --plot    # plot only
"""

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from analytical import exact_score, marginal_pdf
from distributions import (
    SCHEDULE_KINDS, create_distribution, sample_data, forward_sample, sample_time,
    integrated_beta, sigma, beta,
)
from diffusion_policy import (
    DEFAULT_CONFIG, NoisePredictor, train, eps_to_score, reverse_sde_sample,
    probability_flow_sample, sample_quality,
)
from helper_plotting import (
    plot_schedule_shapes, plot_schedule_convergence, plot_learning_order,
    plot_schedule_samples,
)

OUT = os.path.join("plots", "schedules")
SEEDS = [0, 1, 2]
N_STEPS = 30000
EVAL_EVERY = 250        # the callback runs this often, but only evaluates at EVAL_STEPS
EVAL_STEPS = {0, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000,
              12500, 15000, 17500, 20000, 25000, 30000}   # dense early, where things change
N_EVAL = 2000          # samples per checkpoint
N_LEVELS = 16          # noise levels for the score error
BASE = {k: DEFAULT_CONFIG[k] for k in ("beta_min", "beta_max", "t_max")}


# ---------------------------------------------------------------------------
# Schedules: matched end noise, and t <-> sigma conversion
# ---------------------------------------------------------------------------

def t_for_sigma(sig, kind, iters=100):
    """Forward time where sigma_t = sig, by bisection on B(t) = -log(1 - sig^2)."""
    target = -math.log1p(-sig ** 2)
    lo, hi = 0.0, BASE["t_max"]
    for _ in range(iters):
        mid = (lo + hi) / 2
        if integrated_beta(torch.tensor(mid, dtype=torch.float64), **BASE, kind=kind) < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


SIGMA_END = float(sigma(torch.tensor(DEFAULT_CONFIG["t_min"], dtype=torch.float64), **BASE))
T_MIN = {k: t_for_sigma(SIGMA_END, k) for k in SCHEDULE_KINDS}
SIGMA_LEVELS = torch.logspace(math.log10(SIGMA_END), math.log10(0.999), N_LEVELS)


def schedule_args(kind):
    return {**BASE, "kind": kind}


# ---------------------------------------------------------------------------
# Fixed evaluation sets (identical for every checkpoint of a schedule)
# ---------------------------------------------------------------------------

def build_eval(kind, mixture, n_per_level=2000, seed=123):
    """Points x_t ~ p_t at each noise level, with eps* there; and the exact-score samples."""
    weights, means, covs = mixture
    sched = schedule_args(kind)
    g = torch.Generator().manual_seed(seed)
    levels = []
    for sig in SIGMA_LEVELS:
        t = torch.full((n_per_level, 1), t_for_sigma(float(sig), kind))
        x0 = sample_data(len(weights), weights, means, covs, n_per_level, generator=g)
        xt, _ = forward_sample(x0, t, **sched, generator=g)
        s = exact_score(xt, t, weights, means, covs, **sched)
        levels.append({"x": xt, "t": t, "score": s})

    def exact_s(x, t):
        return exact_score(x, t, weights, means, covs, **sched)

    sample_args = {"t_min": T_MIN[kind], "n_steps": DEFAULT_CONFIG["n_sample_steps"], **sched}
    ref = {}
    for name, fn in (("sde", reverse_sde_sample), ("ode", probability_flow_sample)):
        ref[name], _, _ = fn(exact_s, N_EVAL, generator=torch.Generator().manual_seed(seed),
                             **sample_args)
    return {"levels": levels, "ref": ref, "sample_args": sample_args, "seed": seed}


def sample_metrics(x, ref, mixture, component_std):
    weights, means, covs = mixture
    q = sample_quality(x, means, component_std)
    # float64: a far-off sample's density underflows to 0 in float32 (log = -inf)
    q["log_p0"] = torch.log(marginal_pdf(x.double(), 0.0, weights, means, covs, **BASE)).mean().item()
    q["twin"] = (x - ref).norm(dim=1).median().item()
    return q


def make_checkpoint_fn(kind, mixture, ev, component_std, device):
    sched = schedule_args(kind)

    def evaluate(step, model):
        if step not in EVAL_STEPS and step != N_STEPS:
            return None

        def learned_eps(x, t):
            return model(x.to(device), t.to(device)).cpu()

        def learned_s(x, t):
            return eps_to_score(learned_eps(x, t), t, **sched)

        rel = []
        for lv in ev["levels"]:
            s = learned_s(lv["x"], lv["t"])
            rel.append(((s - lv["score"]).pow(2).sum(1).mean()
                        / lv["score"].pow(2).sum(1).mean()).item())
        out = {"rel_err": torch.tensor(rel)}
        for name, fn in (("sde", reverse_sde_sample), ("ode", probability_flow_sample)):
            x, _, _ = fn(learned_s, N_EVAL, generator=torch.Generator().manual_seed(ev["seed"]),
                         **ev["sample_args"])
            out[name] = sample_metrics(x, ev["ref"][name], mixture, component_std)
            if step == N_STEPS:
                out[name + "_samples"] = x
        return out

    return evaluate


# ---------------------------------------------------------------------------
# Training one (schedule, seed)
# ---------------------------------------------------------------------------

def run_one(kind, seed, device):
    path = os.path.join(OUT, f"{kind}_seed{seed}", "history.pt")
    if os.path.exists(path):
        return torch.load(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cfg = {**DEFAULT_CONFIG, "seed": seed, "noise_schedule": kind, "t_min": T_MIN[kind],
           "n_train_steps": N_STEPS}
    torch.manual_seed(seed)
    mixture_and_data = create_distribution(
        n_samples=cfg["n_samples"], n_components=cfg["n_components"],
        radius=cfg["radius"], component_std=cfg["component_std"])
    mixture, x0 = mixture_and_data[:3], mixture_and_data[3]
    ev = build_eval(kind, mixture)
    model = NoisePredictor(hidden_dim=cfg["hidden_dim"], n_layers=cfg["n_layers"],
                           embed_dim=cfg["embed_dim"], time_scale=cfg["time_scale"],
                           activation=cfg["activation"])
    print(f"=== {kind} seed {seed}  (t_min {T_MIN[kind]:.3g}) ===")
    losses, history = train(
        model, x0, t_min=cfg["t_min"], n_steps=N_STEPS, batch_size=cfg["batch_size"],
        lr=cfg["lr"], log_every=5000, device=device, **schedule_args(kind),
        callback=make_checkpoint_fn(kind, mixture, ev, cfg["component_std"], device),
        callback_every=EVAL_EVERY)
    ref_metrics = {name: sample_metrics(ev["ref"][name], ev["ref"][name], mixture,
                                        cfg["component_std"]) for name in ("sde", "ode")}
    result = {
        "kind": kind, "seed": seed, "config": cfg, "losses": losses,
        "steps": [s for s, h in history if h is not None],
        "history": [h for _, h in history if h is not None],
        "ref_metrics": ref_metrics, "ref_samples": ev["ref"],
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        "sigma_levels": SIGMA_LEVELS,
    }
    torch.save(result, path)
    return result


# ---------------------------------------------------------------------------
# Summaries and plots
# ---------------------------------------------------------------------------

def steps_to_converge(r, sampler, tol=0.05):
    """First checkpoint whose mean log p_0 is within tol of the exact-score sampler's."""
    target = r["ref_metrics"][sampler]["log_p0"]
    for step, h in zip(r["steps"], r["history"]):
        if h[sampler]["log_p0"] >= target - tol:
            return step
    return None


def summarize(results):
    lines = [f"Noise schedules matched on total noise B(T) = 10.05 and on end noise "
             f"sigma(t_min) = {SIGMA_END:.4f}.",
             "t_min: " + ", ".join(f"{k} {T_MIN[k]:.3g}" for k in SCHEDULE_KINDS), "",
             f"{'schedule':<9} {'seed':>4}  {'sampler':<4}  {'near blob':>9}  {'blob std':>8}  "
             f"{'log p0':>7}  {'exact log p0':>12}  {'twin dist':>9}  {'steps to within 0.05':>20}"]
    for r in results:
        for sampler in ("sde", "ode"):
            h = r["history"][-1][sampler]
            conv = steps_to_converge(r, sampler)
            lines.append(
                f"{r['kind']:<9} {r['seed']:>4}  {sampler:<4}  {h['near_blob']:9.1%}  "
                f"{h['blob_std']:8.3f}  {h['log_p0']:7.3f}  "
                f"{r['ref_metrics'][sampler]['log_p0']:12.3f}  {h['twin']:9.3f}  "
                f"{conv if conv is not None else 'never':>20}")
    lines += ["", "twin dist = median distance to the exact-score sample from the same start",
              "steps to within 0.05 = first checkpoint (see EVAL_STEPS) whose mean log p0 is",
              "    within 0.05 of the same schedule's exact-score sampler"]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(OUT, "summary.txt"), "w") as f:
        f.write(text + "\n")


def make_plots(results):
    t = torch.linspace(0, BASE["t_max"], 1000, dtype=torch.float64)
    t_log = torch.logspace(-6, 0, 1000, dtype=torch.float64)
    shapes = {k: {"t": t, "beta": beta(t, **BASE, kind=k), "sigma": sigma(t, **BASE, kind=k),
                  "t_log": t_log, "sigma_log": sigma(t_log, **BASE, kind=k),
                  "t_min": T_MIN[k]} for k in SCHEDULE_KINDS}
    plot_schedule_shapes(shapes, SIGMA_END, save_path=os.path.join(OUT, "1_schedules.png"))
    by_kind = {k: [r for r in results if r["kind"] == k] for k in SCHEDULE_KINDS}
    plot_schedule_convergence(by_kind, save_path=os.path.join(OUT, "2_convergence.png"))
    plot_learning_order({k: v[0] for k, v in by_kind.items()},
                        save_path=os.path.join(OUT, "3_learning_order.png"))
    plot_schedule_samples({k: v[0] for k, v in by_kind.items()},
                          save_path=os.path.join(OUT, "4_final_samples.png"))
    plt.close("all")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if "--plot" not in sys.argv:
        for seed in SEEDS:
            for kind in SCHEDULE_KINDS:
                run_one(kind, seed, device)
    results = [torch.load(os.path.join(OUT, f"{k}_seed{s}", "history.pt"))
               for s in SEEDS for k in SCHEDULE_KINDS
               if os.path.exists(os.path.join(OUT, f"{k}_seed{s}", "history.pt"))]
    summarize(results)
    make_plots(results)
