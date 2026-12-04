"""
diffusion_policy.py -- the learned half of the project: a noise-prediction network
eps_theta(x, t), its training loop, and reverse-time sampling back to p_0.

What lives here:
    1. TimeEmbedding, NoisePredictor -- the network eps_theta(x_t, t) -> (B, 2)
    2. eps_to_score                  -- turn the predicted noise into a score estimate
    3. diffusion_loss                -- denoising (eps-prediction) objective
    4. train                         -- optimisation loop over fresh (x0, t, eps) draws
    5. reverse_sde_sample,           -- decode N(0, I) noise back into samples of p_0
       probability_flow_sample
    6. sample_quality                -- how well samples match the 8 blobs
    7. DEFAULT_CONFIG, run_experiment -- one full run (train, sample, save plots and
                                         results to plots/<run_name>/); __main__ runs it
       summarize_runs                 -- table of metrics across saved runs
       run_sweep                      -- vary one setting; comparison figures per sweep

Analysis workflow:
    from diffusion_policy import run_experiment
    run_experiment("baseline")
    run_experiment("time_scale_4", time_scale=4.0)
    run_experiment("long_train", n_train_steps=30000)
    summarize_runs(["baseline", "time_scale_4", "long_train"])
    run_sweep("time_scale", [2.0, 4.0, 16.0, 64.0])   # -> plots/sweeps/time_scale/
Each run's settings, weights, losses, samples and metrics are saved in
plots/<run_name>/results.pt; load it with torch.load(path) to compare runs.

Everything about the data and the forward process (schedule, forward_sample,
sample_time) is imported from distributions.py; nothing here re-implements it.

Shape conventions (same as distributions.py):
    x     : (B, 2)
    t     : (B, 1)  forward time in [0, T]; t = 0 is clean, t = T is ~N(0, I)
    eps   : (B, 2)
    score : (B, 2)
"""

import math
import os
import time

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from distributions import (
    create_distribution, forward_sample, sample_time, beta, sigma,
)
from helper_plotting import (
    plot_time_embedding, plot_eps_field, plot_loss_curve, plot_generated_samples,
    plot_reverse_snapshots, animate_reverse_process, plot_reverse_trajectories,
    plot_decode_map, plot_sweep_samples, plot_sweep_metrics, plot_sweep_decode_maps,
    plot_sweep_losses,
)


# ---------------------------------------------------------------------------
# 1. The network: eps_theta(x_t, t)
# ---------------------------------------------------------------------------

class TimeEmbedding(nn.Module):
    """
    Map a scalar time t (B, 1) to a feature vector (B, embed_dim).

    A raw scalar t is a weak input for an MLP; sinusoidal / random Fourier
    features let the network represent sharp changes in behaviour over t.
        emb(t) = [sin(2 pi W t), cos(2 pi W t)],  W ~ N(0, scale^2), fixed (not trained)
    """

    def __init__(self, embed_dim, scale=16.0):
        super().__init__()
        assert embed_dim % 2 == 0, "embed_dim must be even (half sin, half cos)"
        # Buffer, not Parameter: saved in state_dict and moved by .to(device), never trained.
        self.register_buffer("W", torch.randn(embed_dim // 2) * scale)

    def forward(self, t):
        """t: (B, 1) -> (B, embed_dim)"""
        proj = 2 * math.pi * t * self.W          # (B, 1) * (D/2,) -> (B, D/2)
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)


@torch.no_grad()
def time_embedding_on_grid(time_embed, t_max, n_points=400):
    """
    Evaluate a TimeEmbedding on n_points even times in [0, T], for plot_time_embedding.

    Returns a dict:
        t          : (n_points,)
        emb        : (n_points, D)        features, columns sorted slow -> fast
                                          (sin and cos of each frequency side by side)
        freqs      : (D,)                 |W| of each column, in the same order
        similarity : (n_points, n_points) cosine similarity of emb(t_i) and emb(t_j)
        lag        : (n_points,)          time gaps |t_i - t_j| = 0, dt, 2 dt, ...
        sim_at_lag : (n_points,)          similarity averaged over all pairs at each gap
    """
    t = torch.linspace(0, t_max, n_points).unsqueeze(1)
    emb = time_embed(t)
    half = emb.shape[1] // 2
    order = torch.argsort(time_embed.W.abs())
    cols = torch.stack([order, order + half], dim=1).flatten()   # sin_k, cos_k, ...
    unit = emb / emb.norm(dim=1, keepdim=True)
    similarity = unit @ unit.T
    t = t.flatten()
    return {
        "t": t,
        "emb": emb[:, cols],
        "freqs": time_embed.W.abs()[order].repeat_interleave(2),
        "similarity": similarity,
        "lag": t - t[0],
        "sim_at_lag": torch.stack([similarity.diagonal(k).mean() for k in range(n_points)]),
    }


ACTIVATIONS = {
    "silu": nn.SiLU,    # x * sigmoid(x): smooth everywhere
    "relu": nn.ReLU,    # max(0, x): piecewise linear, kink at 0
    "gelu": nn.GELU,    # x * Phi(x): smooth, close to SiLU
    "tanh": nn.Tanh,    # smooth but saturates at +-1
}


class NoisePredictor(nn.Module):
    """
    MLP that predicts the noise eps used to make x_t from x0:
        eps_theta(x_t, t) ~= eps   where  x_t = a_t x0 + sigma_t eps

    Architecture:
        h = cat([x_t, TimeEmbedding(t)])   -> (B, 2 + embed_dim)
        h -> [Linear -> activation] x n_layers -> Linear -> (B, 2)

    Default activation is ReLU, so the network is piecewise linear in x: the
    predicted field is made of flat patches joined at kinks. A smooth activation
    such as SiLU (x * sigmoid(x)) avoids the kinks, but in a 3-seed comparison
    ReLU gave better samples (near-blob 96.3% vs 93.9% for SiLU at 10k steps;
    see plots/activation/), and the kinks caused no visible artefacts.

    Args:
        hidden_dim : width of each hidden layer
        n_layers   : number of hidden Linear -> activation blocks
        embed_dim  : size of the time embedding (even)
        time_scale : frequency scale of the time embedding (see TimeEmbedding)
        activation : name from ACTIVATIONS ("silu", "relu", "gelu", "tanh")
    """

    def __init__(self, hidden_dim=128, n_layers=3, embed_dim=32, time_scale=16.0,
                 activation="relu"):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}, got {activation!r}")
        self.time_embed = TimeEmbedding(embed_dim, scale=time_scale)

        layers = []
        in_dim = 2 + embed_dim
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden_dim), ACTIVATIONS[activation]()]
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, 2))      # no activation: eps can be any real number
        self.net = nn.Sequential(*layers)

    def forward(self, x, t):
        """x: (B, 2), t: (B, 1) -> predicted eps (B, 2)"""
        h = torch.cat([x, self.time_embed(t)], dim=-1)   # (B, 2 + embed_dim)
        return self.net(h)


@torch.no_grad()
def eps_field_on_grid(eps_fn, times, lim=3.5, n_grid=15):
    """
    A noise prediction -eps(x, t) on an n_grid x n_grid square of x, at each
    time in `times`, for plot_eps_field.

    Args:
        eps_fn : a NoisePredictor, or any function (x (B,2), t (B,1)) -> eps (B,2),
                 so a reference field from elsewhere can be drawn the same way

    -eps is plotted (not eps) because score = -eps / sigma_t: once trained, these
    arrows should point toward the data, i.e. toward the 8 blobs.

    Returns a dict:
        times : (T,)
        xs    : (n_grid,)            grid coordinates along each axis
        neg_eps : (T, n_grid, n_grid, 2)  -eps at grid point (row = y, col = x)
    """
    device = (next(eps_fn.parameters()).device if isinstance(eps_fn, nn.Module)
              else torch.device("cpu"))
    xs = torch.linspace(-lim, lim, n_grid)
    gx, gy = torch.meshgrid(xs, xs, indexing='xy')
    pts = torch.stack([gx.flatten(), gy.flatten()], dim=1).to(device)
    times = torch.as_tensor(times, dtype=pts.dtype)
    fields = []
    for t in times:
        eps = eps_fn(pts, torch.full((pts.shape[0], 1), float(t), device=device))
        fields.append(-eps.cpu().reshape(n_grid, n_grid, 2))
    return {"times": times, "xs": xs, "neg_eps": torch.stack(fields)}


# ---------------------------------------------------------------------------
# 2. Score: from predicted noise to grad log p_t
# ---------------------------------------------------------------------------

def eps_to_score(eps_pred, t, beta_min, beta_max, t_max, kind="linear"):
    """
    Convert predicted noise to a score estimate:
        grad_x log p_t(x) ~= -eps_theta(x, t) / sigma_t

    Why: given x0, x_t ~ N(a_t x0, sigma_t^2 I), whose score is
        grad_x log p(x_t | x0) = -(x_t - a_t x0) / sigma_t^2 = -eps / sigma_t.
    The MSE-optimal eps_theta(x, t) is E[eps | x_t = x], and averaging the
    conditional score over x0 gives the marginal score grad_x log p_t(x).

    Note: 1 / sigma_t blows up as t -> 0 (sigma_t ~ sqrt(beta_min t)), so any
    error in eps_theta is magnified there; this is why sampling stops at t_min.

    Args:
        eps_pred : (B, 2) output of NoisePredictor
        t        : (B, 1) times at which it was evaluated

    Returns:
        score : (B, 2)
    """
    return -eps_pred / sigma(t, beta_min, beta_max, t_max, kind)


# ---------------------------------------------------------------------------
# 3. Training objective
# ---------------------------------------------------------------------------

def diffusion_loss(model, x0, beta_min, beta_max, t_max, t_min, generator=None, kind="linear"):
    """
    Denoising objective (Ho et al. 2020 / Song et al. 2021, eps-parameterisation):
        t   ~ Uniform[t_min, T]          (sample_time)
        x_t, eps = forward_sample(x0, t) (closed-form noising)
        L = mean || eps_theta(x_t, t) - eps ||^2

    This is score matching with weighting lambda(t) = sigma_t^2, which keeps the
    loss on the same scale at every t.

    The loss can never reach 0: eps is random, so the best any model can do is
    predict its average E[eps | x_t]. `model` can be any (x_t, t) -> eps function,
    so a reference predictor can be scored with exactly the same loss.

    Args:
        model : NoisePredictor, or any function (x_t, t) -> eps (B, 2)
        x0    : (B, 2) clean minibatch; t and eps are drawn fresh on every call

    Returns:
        loss : scalar tensor
    """
    t = sample_time(x0.shape[0], t_min, t_max, generator=generator).to(x0.device)
    xt, eps = forward_sample(x0, t, beta_min, beta_max, t_max, generator=generator, kind=kind)
    eps_pred = model(xt, t)
    return (eps_pred - eps).pow(2).sum(dim=1).mean()   # sum over x, y; mean over batch


# ---------------------------------------------------------------------------
# 4. Training loop
# ---------------------------------------------------------------------------

def train(model, x0_data, *, beta_min, beta_max, t_max, t_min, kind="linear",
          n_steps=10000, batch_size=512, lr=1e-3, log_every=500, device="cpu",
          callback=None, callback_every=0):
    """
    Minimise diffusion_loss over random minibatches of the clean data.

    Each step: pick batch_size rows of x0_data, compute the loss (fresh t and eps
    every step), backprop, optimizer step.

    Optimiser: Adam, with the learning rate decayed from lr to 0 along a cosine.
    The loss is very noisy (each batch draws new t and eps), so a constant lr
    leaves the weights jittering around the optimum; decaying it lets them settle.

    callback(step, model): if given, called after every callback_every steps
    (and at step 0, before training) under torch.no_grad, e.g. to evaluate
    checkpoints. Its return values are collected.

    Returns:
        losses : list[float], one per step (for a loss-curve plot)
        and, only if callback is given, also the list of (step, callback result)
    """
    model.to(device).train()
    x0_data = x0_data.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps)
    schedule = dict(beta_min=beta_min, beta_max=beta_max, t_max=t_max, t_min=t_min, kind=kind)

    def checkpoint(step):
        with torch.no_grad():
            model.eval()
            history.append((step, callback(step, model)))
            model.train()

    losses, history = [], []
    if callback is not None:
        checkpoint(0)
    for step in range(1, n_steps + 1):
        idx = torch.randint(0, x0_data.shape[0], (batch_size,), device=device)
        loss = diffusion_loss(model, x0_data[idx], **schedule)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        scheduler.step()

        losses.append(loss.item())
        if log_every and step % log_every == 0:
            recent = sum(losses[-log_every:]) / log_every
            print(f"step {step:>6}/{n_steps}  loss (mean of last {log_every}) {recent:.4f}"
                  f"  lr {scheduler.get_last_lr()[0]:.2e}")
        if callback is not None and callback_every and step % callback_every == 0:
            checkpoint(step)

    model.eval()
    return (losses, history) if callback is not None else losses


# ---------------------------------------------------------------------------
# 5. Reverse-time sampling: decode noise into data
#    Both integrate from t = T down to t = t_min with dt < 0.
#    score_fn(x, t) -> (B, 2) is any score function: normally the learned one,
#    but any other score with the same signature plugs in unchanged.
# ---------------------------------------------------------------------------

def reverse_sde_sample(score_fn, n_samples, *, beta_min, beta_max, t_max, t_min, kind="linear",
                       n_steps=1000, generator=None, return_path=False, x_T=None):
    """
    Euler-Maruyama on the reverse-time VP SDE (Anderson 1982; Song et al. 2021):
        dx = [ -1/2 beta(t) x - beta(t) score(x, t) ] dt + sqrt(beta(t)) dW_bar

    Start: x_T ~ N(0, I), or the given x_T. Step: with h = (T - t_min) / n_steps,
        x <- x + [ 1/2 beta x + beta score ] h + sqrt(beta h) z,   z ~ N(0, I)
    (the signs flip because we step time backwards).

    The last step adds no noise (Song et al. 2021): the injected noise has
    std sqrt(beta h), about 0.03 with the default settings, which would only
    blur the final samples.

    Returns:
        x     : (n_samples, 2) final samples, approximately ~ p_0
        times : (n_steps + 1,) times of the path, T down to t_min
        path  : (n_steps + 1, n_samples, 2) if return_path, else None
    """
    return _reverse_integrate(score_fn, n_samples, stochastic=True,
                              beta_min=beta_min, beta_max=beta_max, t_max=t_max,
                              t_min=t_min, n_steps=n_steps, generator=generator,
                              return_path=return_path, x_T=x_T, kind=kind)


def probability_flow_sample(score_fn, n_samples, *, beta_min, beta_max, t_max, t_min,
                            kind="linear", n_steps=1000, generator=None, return_path=False,
                            x_T=None):
    """
    Deterministic alternative: Euler on the probability-flow ODE, which has the
    same marginals p_t as the SDE but no noise term:
        dx/dt = -1/2 beta(t) [ x + score(x, t) ]
    Stepping backwards with h = (T - t_min) / n_steps:
        x <- x + 1/2 beta [ x + score ] h

    Only the starting point x_T is random; after that each particle follows a
    fixed path, so the same x_T always decodes to the same sample.

    x_T (both samplers): optional (n_samples, 2) starting points instead of
    random N(0, I) draws, e.g. a grid (see decode_map) or the same start for both.

    Returns:
        x     : (n_samples, 2)
        times : (n_steps + 1,) times of the path, T down to t_min
        path  : (n_steps + 1, n_samples, 2) if return_path, else None
    """
    return _reverse_integrate(score_fn, n_samples, stochastic=False,
                              beta_min=beta_min, beta_max=beta_max, t_max=t_max,
                              t_min=t_min, n_steps=n_steps, generator=generator,
                              return_path=return_path, x_T=x_T, kind=kind)


def _reverse_integrate(score_fn, n_samples, *, stochastic, beta_min, beta_max, t_max,
                       t_min, n_steps, generator, return_path, x_T=None, kind="linear"):
    """
    Shared loop for both samplers: start at x_T ~ N(0, I) and step t from T to t_min.

    Each step (h = (T - t_min) / n_steps > 0, time decreasing):
        SDE: x <- x + [ 1/2 beta x + beta score ] h + sqrt(beta h) z   (no z on the last step)
        ODE: x <- x + 1/2 beta [ x + score ] h
    The score is evaluated at the start of each step (explicit Euler).
    """
    h = (t_max - t_min) / n_steps
    times = torch.linspace(t_max, t_min, n_steps + 1)
    x = torch.randn(n_samples, 2, generator=generator) if x_T is None else x_T.clone()
    path = torch.empty(n_steps + 1, n_samples, 2) if return_path else None
    if return_path:
        path[0] = x

    for i in range(n_steps):
        t = torch.full((n_samples, 1), float(times[i]))
        b = beta(t, beta_min, beta_max, t_max, kind)
        score = score_fn(x, t)
        if stochastic:
            x = x + (0.5 * b * x + b * score) * h
            if i < n_steps - 1:
                x = x + torch.sqrt(b * h) * torch.randn(x.shape, generator=generator)
        else:
            x = x + 0.5 * b * (x + score) * h
        if return_path:
            path[i + 1] = x

    return x, times, path


@torch.no_grad()
def decode_map(score_fn, means, component_std, *, beta_min, beta_max, t_max, t_min,
               kind="linear", n_steps=1000, lim=3.5, n_grid=200, n_std=3.0):
    """
    Which blob does each point of noise space decode to?

    Runs the probability-flow ODE (deterministic, so each start has exactly one
    end) from every point of an n_grid x n_grid grid over [-lim, lim]^2, then
    labels each start by the blob nearest to where it ended.

    Args:
        score_fn      : score function for the ODE (normally the learned score)
        means         : (K, 2) blob centres, from create_distribution
        component_std : blob std; an end point further than n_std * component_std
                        from every centre is labelled a "stray" (label -1): it
                        landed between blobs or outside the ring

    Returns a dict:
        xs           : (n_grid,)          grid coordinates along each axis
        start, end   : (n_grid^2, 2)      grid start points and where each decoded to
        label        : (n_grid, n_grid)   blob index 0..K-1, or -1 for stray (row = y)
        noise_share  : (K,)  probability under N(0, I) of decoding to each blob
                             (ideal 1/K each)
        stray_share  : float probability under N(0, I) of decoding to a stray point
    """
    xs = torch.linspace(-lim, lim, n_grid)
    gx, gy = torch.meshgrid(xs, xs, indexing='xy')
    start = torch.stack([gx.flatten(), gy.flatten()], dim=1)
    end, _, _ = probability_flow_sample(score_fn, start.shape[0], x_T=start, n_steps=n_steps,
                                        beta_min=beta_min, beta_max=beta_max,
                                        t_max=t_max, t_min=t_min, kind=kind)
    dist = torch.cdist(end, means)
    label = dist.argmin(dim=1)
    label[dist.min(dim=1).values > n_std * component_std] = -1

    # Weight each grid cell by how likely the sampler is to start there.
    w = torch.exp(-0.5 * start.pow(2).sum(dim=1))
    w = w / w.sum()
    K = means.shape[0]
    noise_share = torch.stack([w[label == k].sum() for k in range(K)])
    return {
        "xs": xs, "start": start, "end": end,
        "label": label.reshape(n_grid, n_grid),
        "noise_share": noise_share,
        "stray_share": w[label == -1].sum().item(),
    }


# ---------------------------------------------------------------------------
# 6. Sample quality, measured against the mixture's own parameters
# ---------------------------------------------------------------------------

def sample_quality(x, means, component_std, n_std=3.0):
    """
    Simple checks of generated samples against the target mixture's parameters.

    Each sample is assigned to its nearest blob centre.

    Args:
        x             : (N, 2) samples
        means         : (K, 2) blob centres, from create_distribution
        component_std : std of each blob

    Returns a dict:
        near_blob   : fraction of samples within n_std * component_std of a centre
                      (clean data scores ~0.985 at n_std = 3; lower = more strays/bridges)
        share_min,  : smallest and largest fraction of samples assigned to one blob
        share_max     (ideal 1/K each; a value near 0 means a blob was dropped)
        blob_std    : average spread of samples around their blob centre, per
                      coordinate (ideal component_std; larger = blobs too wide)
    """
    dist = torch.cdist(x, means)
    nearest = dist.argmin(dim=1)
    K = means.shape[0]
    share = torch.bincount(nearest, minlength=K).float() / len(x)
    stds = [(x[nearest == k] - means[k]).std(dim=0).mean()
            for k in range(K) if (nearest == k).sum() > 1]
    return {
        "near_blob": (dist.min(dim=1).values < n_std * component_std).float().mean().item(),
        "share_min": share.min().item(),
        "share_max": share.max().item(),
        "blob_std": torch.stack(stds).mean().item(),
    }


# ---------------------------------------------------------------------------
# 7. Configuration and one full run
#    Data and schedule settings match the __main__ block of distributions.py.
# ---------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "seed": 0,

    # ---- Target mixture p_0 ----
    "n_samples": 100000,
    "n_components": 8,
    "radius": 2.0,
    "component_std": 0.2,

    # ---- Forward SDE / noise schedule ----
    "t_max": 1.0,
    "beta_min": 0.1,
    "beta_max": 20.0,
    "t_min": 1e-3,
    "noise_schedule": "linear",  # "linear", "constant", "late" (distributions.SCHEDULE_KINDS)

    # ---- Network ----
    "hidden_dim": 128,
    "n_layers": 3,
    "embed_dim": 32,
    "time_scale": 16.0,
    "activation": "relu",   # "silu", "relu", "gelu", "tanh"

    # ---- Training ----
    "n_train_steps": 10000,
    "batch_size": 512,
    "lr": 1e-3,
    "log_every": 1000,

    # ---- Sampling ----
    "n_gen": 5000,
    "n_sample_steps": 1000,

    # ---- Plots ----
    "field_times": [0.01, 0.1, 0.3, 1.0],
    "snapshot_times": [1.0, 0.6, 0.3, 0.15, 0.05, 0.001],
    "n_animate": 2000,      # particles in the GIF
    "n_paths": 12,          # particles in the path plot
    "map_grid": 200,        # decode map resolution (map_grid^2 ODE runs)
    "save_animation": True, # 7_reverse_animation.gif (~6 MB; run_sweep turns it off)
}


def run_experiment(run_name, *, save_dir="plots", show=False, device=None, **overrides):
    """
    One full run: build the data, train, decode samples, and save everything.

    Args:
        run_name  : output folder name; everything goes in save_dir/run_name/
        save_dir  : parent folder for all runs
        show      : also open each plot window (False just saves the files)
        device    : "cuda" / "cpu"; None picks cuda when available
        overrides : any DEFAULT_CONFIG key, e.g. time_scale=4.0, n_train_steps=30000

    Saves in save_dir/run_name/:
        1_time_embedding.png       the time features this network sees
        2_eps_field_untrained.png  network output before training
        3_loss_curve.png
        4_eps_field_trained.png    network output after training
        5_generated_samples.png    data vs reverse-SDE vs probability-flow samples
        6_reverse_snapshots.png    both samplers' particle clouds at several times
        7_reverse_animation.gif    the same, animated (if save_animation)
        8_reverse_paths.png        a few full particle paths, SDE vs ODE, same starts
        9_noise_to_blob_map.png    which region of noise space decodes to which blob
        results.pt                 dict: config, model_state, losses, samples, metrics,
                                   plus means and decode_label for the sweep plots

    Returns the same dict as results.pt, plus the trained model under "model".
    """
    unknown = set(overrides) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg = {**DEFAULT_CONFIG, **overrides}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(save_dir, run_name)
    os.makedirs(out_dir, exist_ok=True)

    def out(filename):
        return os.path.join(out_dir, filename)

    schedule = {"beta_min": cfg["beta_min"], "beta_max": cfg["beta_max"], "t_max": cfg["t_max"],
                "kind": cfg["noise_schedule"]}
    torch.manual_seed(cfg["seed"])
    print(f"=== {run_name} ===  (device {device}, output {out_dir})")

    # 1. Data
    _, means, _, x0 = create_distribution(
        n_samples=cfg["n_samples"], n_components=cfg["n_components"],
        radius=cfg["radius"], component_std=cfg["component_std"],
    )

    # 2. Model, and what it looks like before training
    model = NoisePredictor(hidden_dim=cfg["hidden_dim"], n_layers=cfg["n_layers"],
                           embed_dim=cfg["embed_dim"], time_scale=cfg["time_scale"],
                           activation=cfg["activation"])
    plot_time_embedding(
        {f"time_scale={cfg['time_scale']:g}": time_embedding_on_grid(model.time_embed, cfg["t_max"])},
        save_path=out("1_time_embedding.png"), show=show)
    plot_eps_field(eps_field_on_grid(model, cfg["field_times"]), x0=x0[:3000], title="untrained",
                   save_path=out("2_eps_field_untrained.png"), show=show)

    # 3. Training
    start = time.time()
    losses = train(model, x0, t_min=cfg["t_min"], n_steps=cfg["n_train_steps"],
                   batch_size=cfg["batch_size"], lr=cfg["lr"], log_every=cfg["log_every"],
                   device=device, **schedule)
    train_seconds = time.time() - start
    plot_loss_curve(losses, save_path=out("3_loss_curve.png"), show=show)
    plot_eps_field(eps_field_on_grid(model, cfg["field_times"]), x0=x0[:3000],
                   title=f"trained, {cfg['n_train_steps']} steps",
                   save_path=out("4_eps_field_trained.png"), show=show)

    # 4. Decode noise into samples with the learned score
    @torch.no_grad()
    def learned_score(x, t):
        return eps_to_score(model(x.to(device), t.to(device)).cpu(), t, **schedule)

    # Same seed -> same x_T for both samplers, so their paths can be compared.
    sample_args = {"t_min": cfg["t_min"], "n_steps": cfg["n_sample_steps"], **schedule}
    x_sde, times, path_sde = reverse_sde_sample(
        learned_score, cfg["n_gen"], generator=torch.Generator().manual_seed(cfg["seed"]),
        return_path=True, **sample_args)
    x_ode, _, path_ode = probability_flow_sample(
        learned_score, cfg["n_gen"], generator=torch.Generator().manual_seed(cfg["seed"]),
        return_path=True, **sample_args)
    paths = {"reverse SDE": path_sde, "probability-flow ODE": path_ode}
    plot_generated_samples(x0, {"reverse SDE": x_sde, "probability-flow ODE": x_ode},
                           save_path=out("5_generated_samples.png"), show=show)

    # 5. Sampling over time
    plot_reverse_snapshots(times, paths, cfg["snapshot_times"],
                           save_path=out("6_reverse_snapshots.png"), show=show)
    if cfg["save_animation"]:
        animate_reverse_process(times, {k: v[:, :cfg["n_animate"]] for k, v in paths.items()},
                                save_path=out("7_reverse_animation.gif"), show=show)
    plot_reverse_trajectories(times, paths, n_paths=cfg["n_paths"],
                              save_path=out("8_reverse_paths.png"), show=show)

    # 6. Noise-to-blob map (probability-flow ODE from a grid of starting points)
    dmap = decode_map(learned_score, means, cfg["component_std"], n_grid=cfg["map_grid"],
                      **sample_args)
    plot_decode_map(dmap, means, save_path=out("9_noise_to_blob_map.png"), show=show)

    # 7. Metrics and results
    final_window = min(1000, len(losses))
    metrics = {
        "final_loss": sum(losses[-final_window:]) / final_window,
        "train_seconds": train_seconds,
        "data": sample_quality(x0[:cfg["n_gen"]], means, cfg["component_std"]),
        "sde": sample_quality(x_sde, means, cfg["component_std"]),
        "ode": sample_quality(x_ode, means, cfg["component_std"]),
        "decode_map": {
            "noise_share_min": dmap["noise_share"].min().item(),
            "noise_share_max": dmap["noise_share"].max().item(),
            "stray_share": dmap["stray_share"],
        },
    }
    print(f"final loss (mean of last {final_window} steps): {metrics['final_loss']:.4f}"
          f"   train time {train_seconds:.1f}s")
    for name in ("data", "sde", "ode"):
        q = metrics[name]
        print(f"  {name:<4}  near blob {q['near_blob']:6.1%}   blob share "
              f"{q['share_min']:.3f}-{q['share_max']:.3f}   blob std {q['blob_std']:.3f}")
    d = metrics["decode_map"]
    print(f"  decode map  noise share per blob {d['noise_share_min']:.3f}-{d['noise_share_max']:.3f}"
          f"   stray {d['stray_share']:.1%}")

    results = {
        "run_name": run_name,
        "config": cfg,
        "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
        "losses": losses,
        "samples": {"sde": x_sde, "ode": x_ode},
        "metrics": metrics,
        "means": means,
        "decode_label": dmap["label"].to(torch.int8),    # (map_grid, map_grid), -1 = stray
        "decode_lim": float(dmap["xs"][-1]),
    }
    torch.save(results, out("results.pt"))
    if not show:
        plt.close("all")    # free the figures; many runs in a row otherwise pile up
    return {**results, "model": model}


def summarize_runs(run_names, save_dir="plots", save_path=None):
    """
    Print one row of metrics per run, read from save_dir/<run>/results.pt.

    Columns: final loss, near-blob fraction for SDE and ODE samples, blob spread
    (true value = component_std), the decode map's smallest blob share
    (ideal 1/K) and its stray share. Returns the rows as a list of dicts.
    save_path: also write the table to this text file.
    """
    rows = []
    for name in run_names:
        m = torch.load(os.path.join(save_dir, name, "results.pt"))["metrics"]
        rows.append({
            "run": name,
            "loss": m["final_loss"],
            "sde_near": m["sde"]["near_blob"], "ode_near": m["ode"]["near_blob"],
            "sde_std": m["sde"]["blob_std"], "ode_std": m["ode"]["blob_std"],
            "share_min": m["decode_map"]["noise_share_min"],
            "stray": m["decode_map"]["stray_share"],
        })
    width = max(len(r["run"]) for r in rows)
    lines = [f"{'run':<{width}}  {'loss':>6}  {'SDE near':>8}  {'ODE near':>8}  "
             f"{'SDE std':>7}  {'ODE std':>7}  {'min share':>9}  {'stray':>6}"]
    for r in rows:
        lines.append(f"{r['run']:<{width}}  {r['loss']:6.4f}  {r['sde_near']:8.1%}  "
                     f"{r['ode_near']:8.1%}  {r['sde_std']:7.3f}  {r['ode_std']:7.3f}  "
                     f"{r['share_min']:9.3f}  {r['stray']:6.1%}")
    print("\n".join(lines))
    if save_path is not None:
        with open(save_path, "w") as f:
            f.write("\n".join(lines) + "\n")
    return rows


def run_sweep(param, values, *, save_dir="plots/sweeps", rerun=True, **fixed):
    """
    Vary one DEFAULT_CONFIG setting, one run per value, and build comparison figures.

    Args:
        param  : config key to vary, e.g. "time_scale"
        values : list of values to try (include the default to have a reference)
        rerun  : False reuses runs whose results.pt already exists, so the
                 comparison figures can be rebuilt without retraining
        fixed  : other config overrides applied to every run in the sweep

    Writes save_dir/param/:
        param=<value>/            the usual per-run plots and results.pt (no GIF)
        compare_samples.png       SDE and ODE samples, one column per value
        compare_metrics.png       each metric against the value
        compare_decode_maps.png   noise-to-blob map per value
        compare_loss.png          smoothed loss curves, one per value
        summary.txt               the metrics table
    """
    if param not in DEFAULT_CONFIG:
        raise ValueError(f"unknown config key {param!r}")
    sweep_dir = os.path.join(save_dir, param)
    names = [f"{param}={v:g}" if isinstance(v, float) else f"{param}={v}" for v in values]
    results = []
    for name, v in zip(names, values):
        path = os.path.join(sweep_dir, name, "results.pt")
        if not rerun and os.path.exists(path):
            results.append(torch.load(path))
            continue
        r = run_experiment(name, save_dir=sweep_dir, log_every=0, save_animation=False,
                           **{param: v, **fixed})
        results.append({k: v_ for k, v_ in r.items() if k != "model"})

    default = DEFAULT_CONFIG[param]
    def out(filename):
        return os.path.join(sweep_dir, filename)
    plot_sweep_samples(param, values, results, default=default, save_path=out("compare_samples.png"))
    plot_sweep_metrics(param, values, results, default=default, save_path=out("compare_metrics.png"))
    plot_sweep_decode_maps(param, values, results, default=default,
                           save_path=out("compare_decode_maps.png"))
    plot_sweep_losses(param, values, results, default=default, save_path=out("compare_loss.png"))
    plt.close("all")
    print(f"\n--- sweep: {param} ---")
    summarize_runs(names, save_dir=sweep_dir, save_path=out("summary.txt"))
    return results


# ---------------------------------------------------------------------------
# `python diffusion_policy.py` runs the baseline. Add runs below to compare settings.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_experiment("baseline")

    # Examples of comparison runs:
    # run_experiment("time_scale_4", time_scale=4.0)
    # run_experiment("long_train", n_train_steps=30000)
    # for seed in range(4):
    #     run_experiment(f"baseline_seed{seed}", seed=seed)
