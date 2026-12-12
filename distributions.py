"""
distributions.py -- the data and the forward (noising) process for the project.

What lives here:
    1. build_mixture, sample_data      -- the 2D Gaussian-mixture target p_0
    2. beta, integrated_beta, a, sigma -- the VP noise schedule (SCHEDULE_KINDS)
    3. forward_sample, sample_time     -- noise x0 to time t; draw training times
    4. schedule_on_grid, ...           -- data products for the plots
    5. create_distribution,            -- the two functions other scripts import
       perform_forward_pass

Quick start (all settings and their values are in the __main__ block at the bottom):
    from distributions import create_distribution, perform_forward_pass
    weights, means, covs, x0 = create_distribution(
        n_samples=100000, n_components=8, radius=2.0, component_std=0.2)
    xT, eps = perform_forward_pass(x0, beta_min=0.1, beta_max=20.0, t_max=1.0)

Shape conventions:
    x     : (B, 2)  points in R^2
    t     : (B, 1)  forward noise time in [0, T]; t = 0 is clean data, t = T is ~N(0, I)
    score : (B, 2)

All maths happens in this file. helper_plotting.py only draws the tensors it is given.
"""

import math
import os

import torch

from helper_plotting import (
    animate_forward_process, plot_forward_snapshots, plot_schedule,
    plot_marginal_density_over_time, plot_forward_trajectories,
)

# ---------------------------------------------------------------------------
# 1. Target distribution p_0: K Gaussians evenly spaced on a circle
# ---------------------------------------------------------------------------

def build_mixture(n_components, radius, component_std):
    """
    Mixture parameters: equal weights, means on a circle, identical isotropic covariances.

    Returns:
        weights : (K,)       pi_k = 1/K
        means   : (K, 2)     mu_k = radius * (cos(2 pi k / K), sin(2 pi k / K))
        covs    : (K, 2, 2)  Sigma_k = component_std^2 * I
    """
    weights = torch.full((n_components,), 1.0 / n_components)
    means = torch.stack([radius * torch.tensor([math.cos(2*math.pi*k/n_components), math.sin(2*math.pi*k/n_components)]) for k in range(n_components)])
    covs = (component_std**2 * torch.eye(2).expand(n_components, 2, 2)).clone()
    return weights, means, covs


def sample_data(n_components, weights, means, covariances, n, generator=None):
    """
    Draw n clean points x0 ~ p_0.

    Each point picks a component k with probability pi_k, then x0 = mu_k + L_k z,
    with L_k = cholesky(Sigma_k) and z ~ N(0, I). Cholesky keeps this correct
    for non-isotropic covariances too.

    Returns:
        x0 : (n, 2)
    """
    component_indices = torch.multinomial(weights, n, replacement=True, generator=generator)

    z = torch.randn(n, 2, generator=generator)
    x0 = torch.zeros(n, 2)
    for k in range(n_components):
        idx = (component_indices == k)
        if idx.any():
            L = torch.linalg.cholesky(covariances[k])
            x0[idx] = means[k] + (L @ z[idx].T).T

    return x0

# ---------------------------------------------------------------------------
# 2. Noise schedule (variance-preserving)
#    Each takes t of any shape, usually (B, 1), and returns the same shape.
#
#    kind picks the shape of beta(t). All three add the same total noise
#    B(T) = (beta_min + beta_max) T / 2, so they end at the same a_T and differ
#    only in WHEN the noise is added:
#        "linear"   : beta = beta_min + (beta_max - beta_min) t / T      (default)
#        "constant" : beta = (beta_min + beta_max) / 2                    (early noise)
#        "late"     : beta = beta_min + 2 (beta_max - beta_min) (t / T)^3 (late noise;
#                     reaches 2 beta_max - beta_min at t = T)
# ---------------------------------------------------------------------------

SCHEDULE_KINDS = ("linear", "constant", "late")


def _check_kind(kind):
    if kind not in SCHEDULE_KINDS:
        raise ValueError(f"kind must be one of {SCHEDULE_KINDS}, got {kind!r}")


def beta(t, beta_min, beta_max, t_max, kind="linear"):
    """Noise rate beta(t); its shape over t is set by kind (see above)."""
    _check_kind(kind)
    if kind == "linear":
        return beta_min + (beta_max - beta_min) * t / t_max
    if kind == "constant":
        return (beta_min + beta_max) / 2 + 0 * t
    return beta_min + 2 * (beta_max - beta_min) * (t / t_max) ** 3


def integrated_beta(t, beta_min, beta_max, t_max, kind="linear"):
    """
    B(t) = integral of beta from 0 to t:
        linear   : beta_min t + (beta_max - beta_min) t^2 / (2T)
        constant : (beta_min + beta_max) t / 2
        late     : beta_min t + (beta_max - beta_min) t^4 / (2 T^3)
    """
    _check_kind(kind)
    if kind == "linear":
        return beta_min * t + (beta_max - beta_min) * t**2 / (2 * t_max)
    if kind == "constant":
        return (beta_min + beta_max) * t / 2
    return beta_min * t + (beta_max - beta_min) * t**4 / (2 * t_max**3)


def a(t, beta_min, beta_max, t_max, kind="linear"):
    """Signal scale a_t = exp(-B(t) / 2): how much of x0 is left at time t (1 -> ~0)."""
    B_t = integrated_beta(t, beta_min, beta_max, t_max, kind)
    return torch.exp(-B_t / 2)


def sigma(t, beta_min, beta_max, t_max, kind="linear"):
    """
    Noise scale sigma_t = sqrt(1 - a_t^2): std of X_t given x0 (0 -> ~1).

    Not the mixture's std, and not the SDE diffusion coefficient sqrt(beta(t)).
    Uses -expm1(-B) for 1 - exp(-B) so it stays accurate when t is tiny.
    """
    B_t = integrated_beta(t, beta_min, beta_max, t_max, kind)
    sigma_t = torch.sqrt(-torch.expm1(-B_t))
    return sigma_t


# ---------------------------------------------------------------------------
# 3. Forward noising at a given time, and training-time sampling
# ---------------------------------------------------------------------------

def forward_sample(x0, t, beta_min, beta_max, t_max, generator=None, kind="linear"):
    """
    Sample X_t | x0 ~ N(a_t x0, sigma_t^2 I) in closed form: xt = a_t x0 + sigma_t eps.

    Args:
        x0 : (B, 2) clean points
        t  : (B, 1) forward times (a tensor, not a float)

    Returns:
        xt  : (B, 2) noisy points
        eps : (B, 2) the N(0, I) noise used; this is the denoiser's training target

    Each call uses fresh noise, so calls at different times are independent
    samples, not one path. Use simulate_forward_sde for connected paths.
    """
    eps = torch.randn_like(x0, generator=generator)
    xt = a(t, beta_min, beta_max, t_max, kind) * x0 + sigma(t, beta_min, beta_max, t_max, kind) * eps
    return xt, eps


def sample_time(n, t_min, t_max, generator=None):
    """
    Training times t ~ Uniform[t_min, t_max], shape (n, 1).

    t_min > 0 avoids t = 0, where sigma_t = 0 and the score target blows up.
    """
    sample_times = torch.rand(n, 1, generator=generator) * (t_max - t_min) + t_min
    return sample_times


# ---------------------------------------------------------------------------
# 4. Data products for the plots (passed to helper_plotting.py)
# ---------------------------------------------------------------------------

def schedule_on_grid(beta_min, beta_max, t_max, n_points=500, kind="linear"):
    """
    The whole schedule evaluated on n_points even times in [0, T], for plot_schedule.

    Returns a dict:
        t, beta, B, a, sigma : (n_points,) tensors
        a2_plus_sigma2       : (n_points,) a_t^2 + sigma_t^2, should be 1 everywhere
        t_cross              : float, time where a_t = sigma_t (signal = noise)
    """
    t = torch.linspace(0, t_max, n_points).unsqueeze(1)
    a_t = a(t, beta_min, beta_max, t_max, kind)
    sigma_t = sigma(t, beta_min, beta_max, t_max, kind)
    schedule = {
        "t": t,
        "beta": beta(t, beta_min, beta_max, t_max, kind),
        "B": integrated_beta(t, beta_min, beta_max, t_max, kind),
        "a": a_t,
        "sigma": sigma_t,
        "a2_plus_sigma2": a_t**2 + sigma_t**2,
        "t_cross": t[torch.argmin((a_t - sigma_t).abs())].item(),
    }
    return {k: v.flatten() if torch.is_tensor(v) else v for k, v in schedule.items()}


def marginal_density_over_time(x0, times, beta_min, beta_max, t_max, n_bins=150, lim=4.0,
                               generator=None):
    """
    Histogram of the x-coordinate of X_t at each time, for plot_marginal_density_over_time.

    Returns:
        times   : (T,)
        edges   : (n_bins + 1,) bin edges on [-lim, lim]
        density : (n_bins, T)   column j is the density of X_t[:, 0] at times[j]
    """
    times, xts = forward_marginals(x0, times, beta_min, beta_max, t_max, generator=generator)
    edges = torch.linspace(-lim, lim, n_bins + 1)
    density = torch.stack([
        torch.histogram(xt[:, 0].float(), bins=edges, density=True).hist for xt in xts
    ], dim=1)
    return times, edges, density


def forward_marginals(x0, times, beta_min, beta_max, t_max, generator=None):
    """
    Noise the same x0 to each time in `times` (fresh noise per time), for plot_forward_snapshots.

    Args:
        times : list or 1D tensor of T forward times

    Returns:
        times : (T,)
        xts   : (T, B, 2)  xts[j] ~ p_t at t = times[j]
    """
    times = torch.as_tensor(times, dtype=x0.dtype)
    xts = torch.stack([
        forward_sample(x0, torch.full((x0.shape[0], 1), t.item()),
                       beta_min, beta_max, t_max, generator=generator)[0]
        for t in times
    ])
    return times, xts


def simulate_forward_sde(x0, beta_min, beta_max, t_max, n_steps=500, generator=None):
    """
    One connected noising path per point, for the animation and the trajectory plot.

    Euler-Maruyama steps of the forward SDE  dX = -1/2 beta(t) X dt + sqrt(beta(t)) dW.
    Its marginal at each t matches forward_sample, but the points move continuously.

    Returns:
        times : (n_steps + 1,)
        path  : (n_steps + 1, B, 2)  path[0] = x0
    """
    dt = t_max / n_steps
    times = torch.linspace(0, t_max, n_steps + 1)
    path = torch.empty(n_steps + 1, *x0.shape)
    path[0] = x0
    x = x0.clone()
    for i in range(n_steps):
        b = beta(times[i], beta_min, beta_max, t_max)
        noise = torch.randn(x.shape, generator=generator)
        x = x - 0.5 * b * x * dt + torch.sqrt(b * dt) * noise
        path[i + 1] = x
    return times, path


# ---------------------------------------------------------------------------
# 5. Sanity-check helpers and the two entry points other scripts import
# ---------------------------------------------------------------------------

def empirical_cov(x):
    """Sample covariance (2, 2) of a (B, 2) batch."""
    centered = x - x.mean(dim=0)
    return centered.T @ centered / x.shape[0]


def check_centered_isotropic(x, name, atol=1e-2):
    """Print mean and covariance of x; assert mean ~ 0 and covariance ~ c * I."""
    mean, cov = x.mean(dim=0), empirical_cov(x)
    print(f"{name} mean:", mean)
    print(f"{name} covariance:", cov)
    assert torch.allclose(mean, torch.zeros(2), atol=atol), f"{name} mean is not close to 0"
    assert torch.allclose(cov, torch.diagonal(cov).mean() * torch.eye(2), atol=atol), \
        f"{name} covariance is not close to isotropic"


def create_distribution(*, n_samples, n_components, radius, component_std,
                        generator=None, check=False):
    """
    ENTRY POINT 1: build the target mixture p_0 and draw clean samples from it.

    Args (keyword-only):
        * enforces keyword naming for all arguments
        n_samples     : number of clean points to draw
        n_components  : number of Gaussians, placed evenly on a circle
        radius        : radius of that circle
        component_std : std of each component
        generator     : optional torch.Generator for reproducible draws
        check         : run sanity asserts; needs n_samples around 1e5,
                        since the sample mean must be within 1e-2 of 0

    Returns:
        weights : (n_components,)
        means   : (n_components, 2)
        covs    : (n_components, 2, 2)
        x0      : (n_samples, 2) clean samples
    """
    weights, means, covs = build_mixture(n_components, radius, component_std)
    x0 = sample_data(n_components, weights, means, covs, n_samples, generator=generator)

    if check:
        assert torch.isclose(weights.sum(), torch.tensor(1.0)), "weights do not sum to 1"
        assert means.shape == (n_components, 2), f"means does not have shape ({n_components}, 2)"
        assert covs.shape == (n_components, 2, 2), f"covs does not have shape ({n_components}, 2, 2)"
        check_centered_isotropic(x0, "Clean data")

    return weights, means, covs, x0


def perform_forward_pass(x0, *, beta_min, beta_max, t_max, t=None,
                         generator=None, check=False, plot=False, save_dir=None):
    """
    ENTRY POINT 2: noise clean samples x0 forward to time t (default t_max).

    At t = t_max the output is approximately N(0, I): the starting point
    for reverse-time sampling.

    Args:
        x0        : (B, 2) clean samples, e.g. from create_distribution
        * enforces keyword naming for arguments after x0
        beta_min  : beta at t = 0
        beta_max  : beta at t = t_max
        t_max     : final forward time T
        t         : float in [0, t_max] to noise to; None means t_max
        generator : optional torch.Generator for reproducible draws
        check     : assert the noised points are centred and isotropic
        plot      : show, in order: animation, snapshots, schedule,
                    density over time, SDE paths
        save_dir  : folder to also save those five plots in (e.g. "plots");
                    works with plot=False to save without opening windows

    Returns:
        xt  : (B, 2) noisy samples at time t
        eps : (B, 2) the N(0, I) noise used
    """
    if t is None:
        t = t_max
    xt, eps = forward_sample(x0, torch.full((x0.shape[0], 1), float(t)),
                             beta_min, beta_max, t_max, generator=generator)

    if check:
        check_centered_isotropic(xt, f"Forward sample at t={t}")

    if plot or save_dir is not None:
        def out(filename):
            return None if save_dir is None else os.path.join(save_dir, filename)

        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)

        # One SDE simulation feeds both the animation (first) and the path plot (last).
        # Plots use subsets of x0 (3k / 5k / 20k points) to stay fast.
        sde_times, sde_path = simulate_forward_sde(x0[:3000], beta_min, beta_max, t_max,
                                                   n_steps=600, generator=generator)
        animate_forward_process(sde_times, sde_path,
                                save_path=out("1_forward_animation.gif"), show=plot)

        x0_vis = x0[:5000]
        snap_times, snap_xts = forward_marginals(x0_vis, [0.0, 0.1, 0.2, 0.4, t_max],
                                                 beta_min, beta_max, t_max, generator=generator)
        plot_forward_snapshots(snap_times, snap_xts, x0=x0_vis,
                               save_path=out("2_forward_snapshots.png"), show=plot)

        plot_schedule(schedule_on_grid(beta_min, beta_max, t_max),
                      save_path=out("3_noise_schedule.png"), show=plot)

        dens_times, dens_edges, density = marginal_density_over_time(
            x0[:20000], torch.linspace(0, t_max, 200), beta_min, beta_max, t_max,
            generator=generator)
        plot_marginal_density_over_time(dens_times, dens_edges, density,
                                        save_path=out("4_density_over_time.png"), show=plot)

        plot_forward_trajectories(sde_times, sde_path,
                                  save_path=out("5_forward_sde_paths.png"), show=plot)

    return xt, eps


# ---------------------------------------------------------------------------
# Configuration and sanity run: `python distributions.py`
# Every project setting is set here; copy these values when calling the
# entry points from another script.
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)

    # ---- Target mixture p_0 ----
    n_samples = 100000      # clean points to draw (checks need ~1e5)
    n_components = 8        # Gaussians placed evenly on a circle
    radius = 2.0            # radius of that circle
    component_std = 0.2     # std of each component

    # ---- Forward SDE / noise schedule ----
    t_max = 1.0             # final forward time T
    beta_min = 0.1          # beta(0)
    beta_max = 20.0         # beta(T); larger means x0 is forgotten sooner
    t_min = 1e-3            # smallest training time, for sample_time(n, t_min, t_max)

    weights, means, covs, x0 = create_distribution(
        n_samples=n_samples,
        n_components=n_components,
        radius=radius,
        component_std=component_std,
        check=True,
    )

    xT, eps = perform_forward_pass(
        x0,
        beta_min=beta_min,
        beta_max=beta_max,
        t_max=t_max,
        check=True,
        plot=True,
        save_dir=os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots"),
    )