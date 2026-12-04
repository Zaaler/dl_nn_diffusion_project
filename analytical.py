"""Marginal PDF and score for the project's round Gaussian clusters.

Inputs from distributions.py:
    weights: (8,); positive cluster weights that sum to 1.
    means: (8, 2); the initial cluster means.
    covs: (8, 2, 2); each covariance must be a positive scalar times I_2.
    x: (B, 2) evaluation points, or (2,) for one point.
    t: one forward time, or (B, 1) for a time for each point.
    beta_min, beta_max, t_max: the forward noise schedule parameters.
    kind: the schedule shape, "linear" (default), "constant" or "late"
        (see distributions.SCHEDULE_KINDS).
"""

import math
import torch
from distributions import a, sigma


def _component_values(x, t, weights, means, covs, beta_min, beta_max, t_max, kind="linear"):
    x = torch.as_tensor(x)
    if not x.is_floating_point():
        x = x.float()
    x = x.reshape(-1, 2)  # (B, 2), including B = 1 for a single point.
    t = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(-1, 1)
    weights = torch.as_tensor(weights, dtype=x.dtype, device=x.device)
    means = torch.as_tensor(means, dtype=x.dtype, device=x.device)
    covs = torch.as_tensor(covs, dtype=x.dtype, device=x.device)
    I = torch.eye(2, dtype=x.dtype, device=x.device)

    a_t = a(t, beta_min, beta_max, t_max, kind)
    sigma_t = sigma(t, beta_min, beta_max, t_max, kind)
    log_densities = []
    component_scores = []

    for k in range(len(weights)):
        initial_variance = covs[k, 0, 0]
        if not torch.allclose(covs[k], initial_variance * I):
            raise ValueError("Each cluster covariance must be a scalar times I_2.")

        mean = a_t * means[k]  # (1, 2) or (B, 2), depending on t.
        variance = a_t**2 * initial_variance + sigma_t**2  # (1, 1) or (B, 1)
        difference = x - mean  # (B, 2)
        squared_distance = (difference**2).sum(dim=1, keepdim=True)  # (B, 1)

        log_gaussian = (
            -torch.log(2 * math.pi * variance)
            - squared_distance / (2 * variance)
        )
        log_densities.append((torch.log(weights[k]) + log_gaussian).reshape(-1))
        component_scores.append(-difference / variance)  # (B, 2)

    # Shapes: (8, B) for log densities and (8, B, 2) for component scores.
    return torch.stack(log_densities), torch.stack(component_scores)


def marginal_pdf(x, t, weights, means, covs, *, beta_min, beta_max, t_max, kind="linear"):
    """Return p_{X_t}(x), with one density value for each point."""
    log_densities, _ = _component_values(
        x, t, weights, means, covs, beta_min, beta_max, t_max, kind
    )
    density = torch.exp(log_densities).sum(dim=0)  # (B,)
    if torch.as_tensor(x).ndim == 1:
        return density[0]
    return density


def exact_score(x, t, weights, means, covs, *, beta_min, beta_max, t_max, kind="linear"):
    """Return the mixture score, with the same shape as x."""
    log_densities, component_scores = _component_values(
        x, t, weights, means, covs, beta_min, beta_max, t_max, kind
    )

    # A common scaling cancels in the normalized weights and avoids underflow.
    largest = log_densities.max(dim=0).values
    relative_densities = torch.exp(log_densities - largest)
    r = relative_densities / relative_densities.sum(dim=0)  # (8, B)

    score = torch.zeros_like(component_scores[0])  # (B, 2)
    for k in range(len(weights)):
        score = score + r[k].reshape(-1, 1) * component_scores[k]

    if torch.as_tensor(x).ndim == 1:
        return score[0]
    return score