"""
helper_plotting.py -- visualisation helpers for the diffusion project.

These functions only DRAW. All computation (schedule values, noising, SDE
simulation) happens in distributions.py, and the resulting tensors are passed
in here. This module must not import distributions.py; distributions.py
imports this one, so importing back would be circular.

Each helper returns the matplotlib Figure (or Animation) and calls plt.show()
only when show=True. Pass save_path='plots/name.png' (or .gif for the
animation) to also write the figure to disk.
"""

import matplotlib.pyplot as plt
import torch

# ---------------------------------------------------------------------------
# Small internal helpers
# ---------------------------------------------------------------------------

def draw_unit_gaussian_rings(ax):
    """Draw 1- and 2-sigma circles of N(0, I): where x_T should end up."""
    for r in (1.0, 2.0):
        ax.add_patch(plt.Circle((0, 0), r, fill=False, ls='--', lw=1, color='gray'))


def square_axes(ax, lim):
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect('equal')


def angle_colors(x0):
    """Colour each point by the angle of its clean starting point (which mode it came from)."""
    return None if x0 is None else torch.atan2(x0[:, 1], x0[:, 0])


# ---------------------------------------------------------------------------
# Noise schedule
# ---------------------------------------------------------------------------

def plot_schedule(schedule, save_path=None, show=True):
    """
    Plot beta(t), B(t), a(t), sigma(t) and the check a^2 + sigma^2.

    Args:
        schedule : dict from distributions.schedule_on_grid, with keys
                   t, beta, B, a, sigma, a2_plus_sigma2, t_cross

    The a/sigma panel marks where signal and noise are equal (a = sigma),
    the point where the mixture structure starts to wash out.
    """
    t = schedule["t"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(t, schedule["beta"], label=r'$\beta(t)$')
    axes[0].plot(t, schedule["B"], label=r'$B(t)=\int_0^t\beta$')
    axes[0].set_title('Noise rate')
    axes[0].legend()

    axes[1].plot(t, schedule["a"], label=r'$a_t$ (signal)')
    axes[1].plot(t, schedule["sigma"], label=r'$\sigma_t$ (noise)')
    t_cross = schedule["t_cross"]
    axes[1].axvline(t_cross, color='gray', ls=':', label=f'a = σ at t≈{t_cross:.2f}')
    axes[1].set_title('Signal vs noise scale')
    axes[1].legend()

    axes[2].plot(t, schedule["a2_plus_sigma2"])
    axes[2].set_ylim(0.9, 1.1)
    axes[2].set_title(r'$a_t^2 + \sigma_t^2$ (should be 1)')

    for ax in axes:
        ax.set_xlabel('t')
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Forward process marginals p_t   (data from distributions.forward_marginals)
# ---------------------------------------------------------------------------

def plot_forward_snapshots(times, xts, x0=None, max_points=5000, lim=4.0, save_path=None, show=True):
    """
    Scatter X_t ~ p_t at several forward times, side by side, on shared axes.

    Args:
        times : (T,)       forward times
        xts   : (T, B, 2)  noisy samples at each time
        x0    : (B, 2)     optional clean points; if given, points are coloured
                           by their starting mode so you can watch the modes blur.
    """
    xts = xts[:, :max_points]
    color = angle_colors(None if x0 is None else x0[:max_points])
    fig, axes = plt.subplots(1, len(times), figsize=(3.2 * len(times), 3.6), squeeze=False)
    for ax, t, xt in zip(axes[0], times, xts):
        ax.scatter(xt[:, 0], xt[:, 1], s=2, alpha=0.5, c=color, cmap='hsv' if color is not None else None)
        draw_unit_gaussian_rings(ax)
        ax.set_title(f't = {float(t):.2f}')
        square_axes(ax, lim)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('Forward process marginals $p_t$ (dashed: 1σ, 2σ of N(0, I))')
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


def plot_marginal_density_over_time(times, edges, density, save_path=None, show=True):
    """
    Heatmap of the density of the first coordinate x[0] over time t.

    Args (from distributions.marginal_density_over_time):
        times   : (T,)          forward times, increasing
        edges   : (n_bins + 1,) histogram bin edges
        density : (n_bins, T)   column j is the density of X_t[:, 0] at times[j]

    You can watch the separate modes at t = 0 merge into a single N(0, 1) by t = T.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    im = ax.imshow(density, origin='lower', aspect='auto', cmap='magma',
                   extent=[float(times[0]), float(times[-1]), float(edges[0]), float(edges[-1])])
    fig.colorbar(im, ax=ax, label='density')
    ax.set_xlabel('t')
    ax.set_ylabel(r'$x_t[0]$')
    ax.set_title(r'Density of the first coordinate of $X_t$ over time')
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Forward process paths   (data from distributions.simulate_forward_sde)
# ---------------------------------------------------------------------------

def plot_forward_trajectories(times, path, n_paths=12, lim=4.0, save_path=None, show=True):
    """
    Show individual particles moving under the forward SDE.

    Args:
        times : (S,)        simulation times
        path  : (S, B, 2)   one connected path per particle; the first n_paths are drawn

    Left : 2D paths from x0 (circle) to x_T (cross).
    Right: the first coordinate of each path against time.
    """
    n_paths = min(n_paths, path.shape[1])
    colors = plt.cm.tab20(torch.arange(n_paths).numpy() % 20)

    fig, (ax_xy, ax_t) = plt.subplots(1, 2, figsize=(12, 5))
    for i in range(n_paths):
        ax_xy.plot(path[:, i, 0], path[:, i, 1], lw=0.7, alpha=0.7, color=colors[i])
        ax_xy.plot(*path[0, i], 'o', color=colors[i])
        ax_xy.plot(*path[-1, i], 'x', color=colors[i])
        ax_t.plot(times, path[:, i, 0], lw=0.7, color=colors[i])
    draw_unit_gaussian_rings(ax_xy)
    square_axes(ax_xy, lim)
    ax_xy.set_title('Forward SDE paths (o = x0, x = x_T)')
    ax_t.set_xlabel('t')
    ax_t.set_ylabel(r'$x_t[0]$')
    ax_t.set_title('First coordinate over time')
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


def animate_forward_process(times, path, frame_stride=10, max_points=3000, lim=4.0,
                            interval=80, save_path=None, show=True):
    """
    Animate the particle cloud diffusing from p_0 to N(0, I).

    Args:
        times        : (S,)       simulation times
        path         : (S, B, 2)  connected paths from simulate_forward_sde
        frame_stride : draw every k-th simulation step as one frame

    Pass save_path='forward.gif' to write a GIF (uses Pillow).
    Returns the FuncAnimation; keep a reference to it or it will not play.
    """
    from matplotlib.animation import FuncAnimation

    path = path[:, :max_points]
    color = angle_colors(path[0])

    fig, ax = plt.subplots(figsize=(5, 5))
    scat = ax.scatter(path[0, :, 0], path[0, :, 1], s=3, alpha=0.6, c=color, cmap='hsv')
    draw_unit_gaussian_rings(ax)
    square_axes(ax, lim)
    title = ax.set_title('')

    def update(i):
        scat.set_offsets(path[i].numpy())
        title.set_text(f'Forward process  t = {float(times[i]):.2f}')
        return scat, title

    anim = FuncAnimation(fig, update, frames=range(0, len(times), frame_stride),
                         interval=interval, blit=False)
    if save_path is not None:
        anim.save(save_path, writer='pillow')
    if show:
        plt.show()
    return anim
