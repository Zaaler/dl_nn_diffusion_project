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

import math

import matplotlib.colors as mcolors
import matplotlib.patheffects as patheffects
import matplotlib.pyplot as plt
import torch
from matplotlib.collections import LineCollection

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


# ---------------------------------------------------------------------------
# Network internals   (data from diffusion_policy.time_embedding_on_grid)
# ---------------------------------------------------------------------------

def plot_time_embedding(grids, save_path=None, show=True):
    """
    Show what the network "sees" of t, for one or more embeddings side by side.

    Args:
        grids : dict {label: grid}, each grid from diffusion_policy.time_embedding_on_grid
                (keys t, emb, freqs, similarity, lag, sim_at_lag), e.g.
                {"scale=16": grid16, "scale=4": grid4}

    One row per embedding, all on the same colour scale:
        Left : every embedding feature against t, slowest frequency at the top.
               A vertical slice is the vector fed to the network at that t.
        Right: cosine similarity between the embeddings of every pair of times.
               A narrow bright diagonal means even close times look different.
    Bottom (all embeddings overlaid): average similarity against the time gap
    |t_i - t_j|. The gap where a curve crosses 0.5 is how far apart two times
    must be before the network sees them as different.
    """
    n = len(grids)
    fig = plt.figure(figsize=(13, 4.2 * n + 3.6))
    gs = fig.add_gridspec(n + 1, 2, width_ratios=[1.4, 1],
                          height_ratios=[1] * n + [0.8], hspace=0.45, wspace=0.25)
    heat = dict(cmap='RdBu_r', vmin=-1, vmax=1)

    for row, (label, g) in enumerate(grids.items()):
        t, emb = g["t"], g["emb"]
        t0, t1 = float(t[0]), float(t[-1])

        ax_f = fig.add_subplot(gs[row, 0])
        im = ax_f.imshow(emb.T, aspect='auto', interpolation='nearest',
                         extent=[t0, t1, emb.shape[1] - 0.5, -0.5], **heat)
        ticks = list(range(0, emb.shape[1], 4))
        ax_f.set_yticks(ticks)
        ax_f.set_yticklabels([f'{i}  |W|={float(g["freqs"][i]):.1f}' for i in ticks], fontsize=8)
        ax_f.set_ylabel('feature (slow -> fast)')
        ax_f.set_xlabel('t')
        ax_f.set_title(f'{label}: embedding features over time')

        ax_s = fig.add_subplot(gs[row, 1])
        ax_s.imshow(g["similarity"], origin='lower', extent=[t0, t1, t0, t1], **heat)
        ax_s.set_xlabel(r'$t_i$')
        ax_s.set_ylabel(r'$t_j$')
        ax_s.set_title(f'{label}: cosine similarity')

    fig.colorbar(im, ax=fig.axes, shrink=0.5, label='feature value / similarity')

    ax_l = fig.add_subplot(gs[n, :])
    ax_l.axhline(0.5, color='gray', ls=':', lw=1)
    ax_l.axhline(0.0, color='gray', lw=0.5)
    for label, g in grids.items():
        lag, s = g["lag"], g["sim_at_lag"]
        line, = ax_l.plot(lag, s, lw=2, label=label)
        cross = int(torch.nonzero(s < 0.5)[0])
        ax_l.plot(float(lag[cross]), 0.5, 'o', ms=8, color=line.get_color())
        ax_l.annotate(f'{label}: {float(lag[cross]):.3f}', (float(lag[cross]), 0.5),
                      xytext=(8, 8), textcoords='offset points', fontsize=9)
    ax_l.set_xlim(0, 0.3)
    ax_l.set_xlabel(r'time gap $|t_i - t_j|$')
    ax_l.set_ylabel('mean similarity')
    ax_l.set_title('How quickly embeddings stop looking alike (dot: similarity = 0.5)')
    ax_l.legend()

    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


def plot_eps_field(field, x0=None, title=None, save_path=None, show=True):
    """
    The network's -eps prediction as an arrow field, one panel per time.

    Args:
        field : dict from diffusion_policy.eps_field_on_grid (times, xs, neg_eps)
        x0    : optional (B, 2) clean points, drawn faintly so you can see where
                the arrows should be pointing
        title : figure title, e.g. 'untrained' or 'after 10k steps'

    Arrows show direction only (all drawn the same length so they stay visible);
    the shading behind them shows the length |eps|, on one colour scale shared by
    all panels. A trained model's arrows point toward the blobs at
    small t and toward the origin at large t (where p_t is ~N(0, I)).
    """
    times, xs, neg_eps = field["times"], field["xs"], field["neg_eps"]
    mag = neg_eps.norm(dim=-1)
    vmax = float(mag.max())
    lim = float(xs[-1])
    spacing = float(xs[1] - xs[0])
    fig, axes = plt.subplots(1, len(times), figsize=(3.4 * len(times), 3.8), squeeze=False)
    for ax, t, f, m in zip(axes[0], times, neg_eps, mag):
        # Full white -> navy ramp; arrows get a white outline to stay visible on dark shading.
        im = ax.imshow(m, origin='lower', extent=[-lim, lim, -lim, lim],
                       cmap='Blues', vmin=0, vmax=vmax, interpolation='bilinear')
        if x0 is not None:
            ax.scatter(x0[:, 0], x0[:, 1], s=1, alpha=0.25, color='tab:orange')
        unit = f / m.clamp_min(1e-8).unsqueeze(-1)
        ax.quiver(xs, xs, unit[..., 0], unit[..., 1], color='black',
                  edgecolor='white', linewidth=0.6,
                  angles='xy', scale_units='xy', scale=1 / (0.8 * spacing), pivot='mid',
                  width=0.008, headwidth=4, headlength=4, headaxislength=3.5)
        ax.set_title(f't = {float(t):.2f}')
        square_axes(ax, lim)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label=r'$|\hat\varepsilon|$')
    fig.suptitle(r'Noise prediction $-\hat\varepsilon(x, t)$'
                 + (f'  ({title})' if title else '') + '   orange: clean data')
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Training   (data from diffusion_policy.train)
# ---------------------------------------------------------------------------

def plot_loss_curve(losses, floor=None, baseline=2.0, window=200, save_path=None, show=True):
    """
    Training loss per step, with a moving average and the two reference levels.

    Args:
        losses   : list of per-step losses from diffusion_policy.train
        floor    : optional loss of the best possible predictor, if one is available;
                   the gap between the curve and this line is what is left to learn
        baseline : loss of predicting eps = 0 (E|eps|^2 = 2 in 2D)
        window   : steps in the moving average
    """
    losses = torch.as_tensor(losses)
    steps = torch.arange(1, len(losses) + 1)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(steps, losses, lw=0.5, alpha=0.3, color='tab:blue', label='per step')
    if len(losses) >= window:
        avg = losses.unfold(0, window, 1).mean(dim=1)
        ax.plot(steps[window - 1:], avg, lw=2, color='tab:blue', label=f'mean of last {window}')
    ax.axhline(baseline, color='gray', ls='--', lw=1)
    ax.annotate(f'predict 0: {baseline:.2f}', (len(losses), baseline), xytext=(-4, 4),
                textcoords='offset points', ha='right', fontsize=9, color='gray')
    if floor is not None:
        ax.axhline(floor, color='black', ls=':', lw=1.5)
        ax.annotate(f'best possible: {floor:.3f}', (len(losses), floor), xytext=(-4, -12),
                    textcoords='offset points', ha='right', fontsize=9)
    ax.set_xlabel('training step')
    ax.set_ylabel('loss')
    ax.set_ylim(0, max(baseline, float(losses[:50].max())) * 1.05)
    ax.set_title('Training loss')
    ax.legend(loc='upper center')
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Generated samples   (data from diffusion_policy.reverse_sde_sample /
#                      probability_flow_sample)
# ---------------------------------------------------------------------------

def plot_generated_samples(x0, generated, max_points=5000, lim=3.5, save_path=None, show=True):
    """
    The clean data next to each sampler's output, on identical axes.

    Args:
        x0        : (B, 2) clean data samples, the target
        generated : dict {label: (N, 2) samples}, e.g.
                    {"reverse SDE": x_sde, "probability-flow ODE": x_ode}
    """
    panels = {"data $p_0$": x0, **generated}
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4.3), squeeze=False)
    for ax, (label, x) in zip(axes[0], panels.items()):
        x = x[:max_points]
        ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.4,
                   color='tab:orange' if ax is axes[0][0] else 'tab:blue')
        ax.set_title(f'{label}  (n = {len(x)})')
        square_axes(ax, lim)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle('Clean data vs. samples decoded from N(0, I) noise')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Reverse process over time   (paths from diffusion_policy samplers with
#                              return_path=True; decode map from decode_map)
#
# Particles are coloured by the angle of where they END (which blob they reach),
# on a fixed hue wheel, so the same blob has the same colour in every plot.
# ---------------------------------------------------------------------------

ANGLE_COLOR = dict(cmap='hsv', vmin=-torch.pi, vmax=torch.pi)
STRAY_GRAY = (0.82, 0.82, 0.82)


def end_angle(path):
    """Angle of each particle's final position, (B,)."""
    return torch.atan2(path[-1, :, 1], path[-1, :, 0])


def nearest_time_index(times, t):
    return int(torch.argmin((times - t).abs()))


def plot_reverse_snapshots(times, paths, snap_times, max_points=5000, lim=3.5,
                           save_path=None, show=True):
    """
    Particle clouds part-way through sampling: one row per sampler, one column per time.

    Args:
        times      : (S,)        sampler times, T down to t_min
        paths      : dict {label: (S, B, 2) path}; same x_T for every sampler
        snap_times : times to show (the nearest recorded step is used)

    Colour = the blob each particle ends in, so you can see when the choice of
    blob is made: colours are mixed at t = T and sort into wedges, then blobs.
    """
    labels = list(paths)
    fig, axes = plt.subplots(len(labels), len(snap_times),
                             figsize=(2.9 * len(snap_times), 3.1 * len(labels)), squeeze=False)
    for r, label in enumerate(labels):
        path = paths[label][:, :max_points]
        color = end_angle(path)
        for c, st in enumerate(snap_times):
            ax = axes[r][c]
            i = nearest_time_index(times, st)
            ax.scatter(path[i, :, 0], path[i, :, 1], s=1.5, alpha=0.5, c=color, **ANGLE_COLOR)
            draw_unit_gaussian_rings(ax)
            square_axes(ax, lim)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f't = {float(times[i]):.3g}')
            if c == 0:
                ax.set_ylabel(label)
    fig.suptitle('Reverse process: noise (left) to data (right).  '
                 'Colour = blob each particle ends in.  Dashed: 1σ, 2σ of N(0, I)')
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


def animate_reverse_process(times, paths, frame_stride=10, hold_frames=15, lim=3.5,
                            interval=80, save_path=None, show=True):
    """
    Animate every sampler side by side, from N(0, I) at t = T to data at t_min.

    Args:
        times        : (S,) sampler times
        paths        : dict {label: (S, B, 2) path}
        frame_stride : draw every k-th step as one frame
        hold_frames  : extra copies of the last frame, so the result stays on screen

    Pass save_path='reverse.gif' to write a GIF (uses Pillow).
    Returns the FuncAnimation; keep a reference to it or it will not play.
    """
    from matplotlib.animation import FuncAnimation

    labels = list(paths)
    fig, axes = plt.subplots(1, len(labels), figsize=(4.6 * len(labels), 4.9), squeeze=False)
    scats = []
    for ax, label in zip(axes[0], labels):
        path = paths[label]
        scats.append(ax.scatter(path[0, :, 0], path[0, :, 1], s=3, alpha=0.6,
                                c=end_angle(path), **ANGLE_COLOR))
        draw_unit_gaussian_rings(ax)
        square_axes(ax, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(label)
    title = fig.suptitle('')

    last = len(times) - 1
    frames = list(range(0, last, frame_stride)) + [last] * (hold_frames + 1)

    def update(i):
        for scat, label in zip(scats, labels):
            scat.set_offsets(paths[label][i].numpy())
        title.set_text(f'Reverse process  t = {float(times[i]):.3f}')
        return (*scats, title)

    anim = FuncAnimation(fig, update, frames=frames, interval=interval, blit=False)
    if save_path is not None:
        anim.save(save_path, writer='pillow')
    if show:
        plt.show()
    return anim


def plot_reverse_trajectories(times, paths, n_paths=12, lim=3.5, save_path=None, show=True):
    """
    Full paths of a few particles, one column per sampler, all from the same x_T.

    Args:
        times   : (S,) sampler times, T down to t_min
        paths   : dict {label: (S, B, 2) path}; the first n_paths particles are drawn

    Top   : 2D paths from start (circle) to end (cross).
    Bottom: first coordinate against t (time runs right to left, as in sampling).
    The SDE paths are jagged (fresh noise every step); the ODE paths are smooth.
    """
    labels = list(paths)
    fig, axes = plt.subplots(2, len(labels), figsize=(5.5 * len(labels), 9),
                             gridspec_kw={'height_ratios': [1.3, 1]}, squeeze=False)
    cmap = plt.get_cmap(ANGLE_COLOR['cmap'])
    for c, label in enumerate(labels):
        path = paths[label][:, :n_paths]
        hue = (end_angle(path) + torch.pi) / (2 * torch.pi)
        ax_xy, ax_t = axes[0][c], axes[1][c]
        for i in range(path.shape[1]):
            col = cmap(float(hue[i]))
            ax_xy.plot(path[:, i, 0], path[:, i, 1], lw=0.8, alpha=0.8, color=col)
            ax_xy.plot(*path[0, i], 'o', ms=6, color=col, mec='black', mew=0.5)
            ax_xy.plot(*path[-1, i], 'X', ms=8, color=col, mec='black', mew=0.5)
            ax_t.plot(times, path[:, i, 0], lw=0.8, color=col)
        draw_unit_gaussian_rings(ax_xy)
        square_axes(ax_xy, lim)
        ax_xy.set_title(f'{label}: paths (o = noise start, X = sample)')
        ax_t.set_xlim(float(times[0]), float(times[-1]))     # T on the left, t_min on the right
        ax_t.set_xlabel('t (sampling runs right)')
        ax_t.set_ylabel(r'$x_t[0]$')
        ax_t.set_title('First coordinate over time')
    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


def blob_palette(means):
    """(K + 1, 3) RGB: blob k coloured by its angle on the hue wheel; last row (index -1) = stray gray."""
    cmap = plt.get_cmap(ANGLE_COLOR['cmap'])
    hue = (torch.atan2(means[:, 1], means[:, 0]) + torch.pi) / (2 * torch.pi)
    rgb = torch.tensor([cmap(float(h))[:3] for h in hue])
    return torch.cat([rgb, torch.tensor([STRAY_GRAY])])


def plot_decode_map(dmap, means, max_end_points=20000, save_path=None, show=True):
    """
    Which region of noise space turns into which blob (probability-flow ODE).

    Args:
        dmap  : dict from diffusion_policy.decode_map
                (xs, start, end, label, noise_share, stray_share)
        means : (K, 2) blob centres (fix each blob's colour by its angle)

    Left  : every grid start point, coloured by the blob it decodes to; gray =
            "stray", ends far from every blob (between blobs or outside the ring). Dashed rings: 1σ, 2σ of N(0, I),
            where nearly all real sampler starts lie.
    Middle: where those start points end up, same colours.
    Right : probability under N(0, I) of reaching each blob (ideal 1/K) and of
            becoming a stray.
    """
    xs, label = dmap["xs"], dmap["label"]
    lim = float(xs[-1])
    K = means.shape[0]
    palette = blob_palette(means)
    blob_rgb = palette[:K]

    fig, (ax_map, ax_end, ax_bar) = plt.subplots(
        1, 3, figsize=(16, 5.2), gridspec_kw={'width_ratios': [1, 1, 0.9]})

    ax_map.imshow(palette[label].numpy(), origin='lower', extent=[-lim, lim, -lim, lim],
                  interpolation='nearest')
    draw_unit_gaussian_rings(ax_map)
    square_axes(ax_map, lim)
    ax_map.set_title('Noise start point, coloured by the blob\nit decodes to (gray = stray, far from all blobs)')

    flat = label.flatten()
    step = max(1, len(flat) // max_end_points)
    end, lab = dmap["end"][::step], flat[::step]
    ax_end.scatter(end[:, 0], end[:, 1], s=1.5, alpha=0.5, c=palette[lab].numpy())
    ax_end.scatter(means[:, 0], means[:, 1], marker='+', s=60, color='black', lw=1)
    square_axes(ax_end, lim)
    ax_end.set_title('Where each grid point ends up\n(+ = blob centre)')

    shares = dmap["noise_share"]
    ax_bar.bar(range(K), shares, color=blob_rgb.numpy(), edgecolor='white', linewidth=2)
    ax_bar.bar(K, dmap["stray_share"], color=STRAY_GRAY, edgecolor='white', linewidth=2)
    ax_bar.axhline(1 / K, color='black', ls=':', lw=1.5)
    ax_bar.annotate(f'ideal 1/{K} = {1 / K:.3f}', (K + 0.4, 1 / K), xytext=(0, 4),
                    textcoords='offset points', ha='right', fontsize=9,
                    bbox=dict(facecolor='white', edgecolor='none', pad=1))
    ax_bar.set_ylim(0, max(1 / K, float(shares.max()), dmap["stray_share"]) * 1.18)
    for k, v in enumerate([*shares.tolist(), dmap["stray_share"]]):
        ax_bar.annotate(f'{v:.3f}', (k, v), xytext=(0, 2), textcoords='offset points',
                        ha='center', fontsize=8)
    ax_bar.set_xticks(range(K + 1), [str(k) for k in range(K)] + ['stray'])
    ax_bar.set_xlabel('blob (numbered by angle, as in create_distribution)')
    ax_bar.set_ylabel('probability under N(0, I)')
    ax_bar.set_title('Share of the noise that reaches each blob')

    fig.tight_layout()
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


# ---------------------------------------------------------------------------
# Sweep comparisons   (results from diffusion_policy.run_sweep: one results.pt
#                      dict per value of the swept setting)
#
# The default value's column / tick is marked "(default)" in every figure.
# SDE is always blue and ODE always purple.
# ---------------------------------------------------------------------------

SAMPLER_STYLE = {"sde": dict(color='tab:blue', label='reverse SDE', marker='o'),
                 "ode": dict(color='tab:purple', label='probability-flow ODE', marker='s')}


def sweep_labels(param, values, default):
    return [f"{v:g}" + ("\n(default)" if v == default else "") if isinstance(v, (int, float))
            else str(v) + ("\n(default)" if v == default else "") for v in values]


def _finish(fig, save_path, show):
    if save_path is not None:
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
    if show:
        plt.show()
    return fig


def plot_sweep_samples(param, values, results, default=None, max_points=3000, lim=3.5,
                       save_path=None, show=False):
    """
    Generated samples for every value of the swept setting.
    Rows: reverse SDE, probability-flow ODE. Columns: one per value.
    Each panel title gives the near-blob fraction; '+' marks the true blob centres.
    """
    labels = sweep_labels(param, values, default)
    fig, axes = plt.subplots(2, len(values), figsize=(3.0 * len(values), 6.6), squeeze=False)
    for c, (label, r) in enumerate(zip(labels, results)):
        for row, key in enumerate(("sde", "ode")):
            ax = axes[row][c]
            x = r["samples"][key][:max_points]
            ax.scatter(x[:, 0], x[:, 1], s=1.5, alpha=0.4, color=SAMPLER_STYLE[key]['color'])
            means = r["means"]
            ax.scatter(means[:, 0], means[:, 1], marker='+', s=50, color='black', lw=1)
            square_axes(ax, lim)
            ax.set_xticks([])
            ax.set_yticks([])
            near = r["metrics"][key]["near_blob"]
            ax.set_title(f"{param} = {label.replace(chr(10), ' ')}\nnear blob {near:.1%}"
                         if row == 0 else f"near blob {near:.1%}", fontsize=9)
            if c == 0:
                ax.set_ylabel(SAMPLER_STYLE[key]['label'])
    fig.suptitle(f'Samples vs {param}  (+ = true blob centres)')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _finish(fig, save_path, show)


def plot_sweep_metrics(param, values, results, default=None, save_path=None, show=False):
    """
    Every metric against the swept value (values on evenly spaced ticks, in the order given).

    Panels (dotted line = ideal):
        near blob          higher is better; clean data shown as the gray line
        blob spread / true 1 is ideal; >1 = blobs too wide
        stray share        decode map, lower is better
        min blob share / ideal (1/K)   1 = balanced, near 0 = a blob was dropped
        final loss         not comparable across beta / t_min settings (different floor)
    """
    labels = sweep_labels(param, values, default)
    xs = list(range(len(values)))
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.2))

    def series(fn):
        return [fn(r) for r in results]

    ax = axes[0]
    ax.plot(xs, series(lambda r: r["metrics"]["data"]["near_blob"]), color='gray', ls='--', lw=1,
            label='clean data')
    for key, st in SAMPLER_STYLE.items():
        ax.plot(xs, series(lambda r: r["metrics"][key]["near_blob"]), lw=2, ms=7, **st)
    ax.set_title('Samples near a blob (higher = better)')
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.legend(fontsize=8)

    ax = axes[1]
    for key, st in SAMPLER_STYLE.items():
        ax.plot(xs, series(lambda r: r["metrics"][key]["blob_std"] / r["config"]["component_std"]),
                lw=2, ms=7, **st)
    ax.axhline(1.0, color='black', ls=':', lw=1.5)
    ax.set_title('Blob spread ÷ true std (1 = ideal)')

    ax = axes[2]
    ax.plot(xs, series(lambda r: r["metrics"]["decode_map"]["stray_share"]), lw=2, ms=7,
            color=SAMPLER_STYLE['ode']['color'], marker='s')
    ax.set_ylim(bottom=0)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}'))
    ax.set_title('Stray share, decode map (lower = better)')

    ax = axes[3]
    ax.plot(xs, series(lambda r: r["metrics"]["decode_map"]["noise_share_min"]
                       * r["config"]["n_components"]), lw=2, ms=7,
            color=SAMPLER_STYLE['ode']['color'], marker='s')
    ax.axhline(1.0, color='black', ls=':', lw=1.5)
    ax.set_ylim(0, 1.1)
    ax.set_title('Smallest blob share ÷ ideal (1 = balanced)')

    ax = axes[4]
    ax.plot(xs, series(lambda r: r["metrics"]["final_loss"]), lw=2, ms=7, color='black', marker='o')
    ax.set_title('Final training loss')

    for ax in axes:
        ax.set_xticks(xs, labels)
        ax.set_xlabel(param)
        ax.grid(alpha=0.3)
        if default in values:
            ax.axvspan(values.index(default) - 0.3, values.index(default) + 0.3,
                       color='gray', alpha=0.12, lw=0)
    fig.suptitle(f'Metrics vs {param}  (shaded = default)')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _finish(fig, save_path, show)


def plot_sweep_decode_maps(param, values, results, default=None, save_path=None, show=False):
    """
    The noise-to-blob map (probability-flow ODE from a grid) for every value, in one row.
    Gray = stray. Dashed rings: 1σ, 2σ of N(0, I), where real sampler starts lie.
    """
    labels = sweep_labels(param, values, default)
    fig, axes = plt.subplots(1, len(values), figsize=(3.3 * len(values), 3.8), squeeze=False)
    for ax, label, r in zip(axes[0], labels, results):
        lab = r["decode_label"].long()
        lim = r["decode_lim"]
        ax.imshow(blob_palette(r["means"])[lab].numpy(), origin='lower',
                  extent=[-lim, lim, -lim, lim], interpolation='nearest')
        draw_unit_gaussian_rings(ax)
        square_axes(ax, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{param} = {label.replace(chr(10), ' ')}\n"
                     f"stray {r['metrics']['decode_map']['stray_share']:.1%}", fontsize=9)
    fig.suptitle(f'Which noise decodes to which blob, vs {param}  (gray = stray)')
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _finish(fig, save_path, show)


def plot_sweep_losses(param, values, results, default=None, window=200, save_path=None, show=False):
    """
    Training loss (moving average) for every value, overlaid.
    Colours run light -> dark in the order the values are given; default drawn thicker.
    Note: runs with different beta / t_min have different best-possible losses.
    """
    labels = sweep_labels(param, values, default)
    cmap = plt.get_cmap('viridis')
    fig, ax = plt.subplots(figsize=(9, 4.5))
    lo, hi = float('inf'), 0.0
    for i, (v, label, r) in enumerate(zip(values, labels, results)):
        losses = torch.as_tensor(r["losses"])
        avg = losses.unfold(0, window, 1).mean(dim=1)
        steps = torch.arange(window, len(losses) + 1)
        ax.plot(steps, avg, lw=3 if v == default else 1.6,
                color=cmap(0.9 * i / max(1, len(values) - 1)),
                label=f"{param} = {label.replace(chr(10), ' ')}")
        lo, hi = min(lo, float(avg.min())), max(hi, float(avg[len(avg) // 10]))
    ax.set_ylim(lo - 0.02, hi + 0.05)
    ax.set_xlabel('training step')
    ax.set_ylabel(f'loss (mean of last {window} steps)')
    ax.set_title(f'Training loss vs {param}')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _finish(fig, save_path, show)


# ---------------------------------------------------------------------------
# Learned vs exact score   (results from compare_exact.py; the exact score is
#                           the partner's analytical.exact_score)
#
# Learned is always blue and exact always black, as in the comparison text.
# ---------------------------------------------------------------------------

def plot_exact_error_over_time(curves, save_path=None, show=False):
    """
    How the learned model's error depends on t (x_t drawn from the true p_t).

    Left : the denoising loss at each t split into the unavoidable floor
           E||eps* - eps||^2 and the model's excess E||eps_theta - eps*||^2.
    Right: relative score error E||s_theta - s||^2 / E||s||^2.
    """
    t = curves["times"]
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax_l.plot(t, curves["loss"], color='tab:blue', lw=2, label='learned loss  E||ε_θ − ε||²')
    ax_l.plot(t, curves["floor"], color='black', lw=2, ls='--',
              label='floor  E||ε* − ε||²  (exact predictor)')
    ax_l.plot(t, curves["excess"], color='tab:red', lw=2, label='excess  E||ε_θ − ε*||²')
    ax_l.set_yscale('log')
    ax_l.set_title('Denoising loss at each t = floor + excess')
    ax_r.plot(t, curves["rel_score"], color='tab:red', lw=2)
    ax_r.set_yscale('log')
    ax_r.set_title('Relative score error  E||s_θ − s||² / E||s||²')
    for ax in (ax_l, ax_r):
        ax.set_xscale('log')
        ax.set_xlabel('t (log scale)')
        ax.grid(alpha=0.3, which='both')
    ax_l.legend(fontsize=9)
    fig.tight_layout()
    return _finish(fig, save_path, show)


def plot_exact_error_map(emap, means, save_path=None, show=False, per_panel=False,
                         label='||ε_θ − ε*||',
                         title='Learned vs exact noise prediction'):
    """
    Where in space the learned noise prediction is wrong.
    Colour: ||eps_theta(x, t) - eps*(x, t)|| on a grid. White contours: the true
    density p_t (levels at 10%, 1% and 0.1% of its peak), i.e. where training data
    at time t actually lies. Blob centres scaled by a_t are not drawn; + marks
    the clean centres.
    per_panel: give each t its own colour scale and colorbar (needed for the score
    error, which grows like 1/sigma_t as t -> 0, so one shared scale hides large t).
    """
    xs, err, dens = emap["xs"], emap["err"], emap["density"]
    lim = float(xs[-1])
    n = len(emap["times"])
    vmax = float(torch.quantile(err.flatten(), 0.99))
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.4), squeeze=False)
    for ax, t, e, d in zip(axes[0], emap["times"], err, dens):
        if per_panel:
            vmax = float(torch.quantile(e.flatten(), 0.99))
        im = ax.imshow(e.numpy(), origin='lower', extent=[-lim, lim, -lim, lim],
                       cmap='magma', vmin=0, vmax=vmax)
        if per_panel:
            fig.colorbar(im, ax=ax, shrink=0.8, label=label)
        peak = float(d.max())
        ax.contour(xs.numpy(), xs.numpy(), d.numpy(), levels=[1e-3 * peak, 1e-2 * peak, 1e-1 * peak],
                   colors='white', linewidths=0.7, alpha=0.8)
        ax.scatter(means[:, 0], means[:, 1], marker='+', s=40, color='cyan', lw=1)
        square_axes(ax, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f't = {t:g}')
    if not per_panel:
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, label=label)
    fig.suptitle(f'{title}  (white: p_t at 10%, 1%, 0.1% of peak)')
    return _finish(fig, save_path, show)


def plot_score_error_with_density(smap, means, sigmas, points=None, shared_scale=False,
                                  save_path=None, show=False):
    """
    Two rows, one column per t (in the order given, e.g. noisy -> clean):
        top    the noised mixture p_t (exact density), each panel scaled to its own peak;
               or, if points is given, samples from p_t: points = {"xt": [(n, 2) per t],
               "angle": (n,) angle of each point's clean x0, used as its colour}
        bottom ||s_theta - s||, the learned minus the analytical score, one colour scale
               per panel (the error grows like 1/sigma_t), white contours of p_t at
               10%, 1%, 0.1% of its peak. shared_scale: one log colour scale for all
               panels instead (errors span ~0.01 to ~20, so a shared linear scale would
               leave the large-t panels black).
    + marks the clean blob centres.
    """
    xs, err, dens = smap["xs"], smap["err"], smap["density"]
    lim = float(xs[-1])
    n = len(smap["times"])
    fig, axes = plt.subplots(2, n, figsize=(3.9 * n, 8.3), squeeze=False, layout='constrained')
    norm = None
    if shared_scale:
        flat = err.flatten()
        norm = mcolors.LogNorm(vmin=max(float(torch.quantile(flat, 0.01)), 1e-3),
                               vmax=float(torch.quantile(flat, 0.995)))
    for j, (t, s, e, d) in enumerate(zip(smap["times"], sigmas, err, dens)):
        peak = float(d.max())
        ax = axes[0, j]
        if points is None:
            ax.imshow((d / peak).numpy(), origin='lower', extent=[-lim, lim, -lim, lim],
                      cmap='Blues', vmin=0, vmax=1)
        else:
            x = points["xt"][j]
            ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.5, lw=0, c=points["angle"], **ANGLE_COLOR)
        ax.set_title(f't = {t:g}   (σₜ = {s:.2f})', fontsize=12)
        ax = axes[1, j]
        if shared_scale:
            im = ax.imshow(e.numpy(), origin='lower', extent=[-lim, lim, -lim, lim], cmap='magma',
                           norm=norm)
        else:
            im = ax.imshow(e.numpy(), origin='lower', extent=[-lim, lim, -lim, lim], cmap='magma',
                           vmin=0, vmax=float(torch.quantile(e.flatten(), 0.99)))
        cs = ax.contour(xs.numpy(), xs.numpy(), d.numpy(),
                        levels=[1e-3 * peak, 1e-2 * peak, 1e-1 * peak],
                        colors='white', linewidths=0.7, alpha=0.8)
        if shared_scale:   # light panels at small t: outline the contours so they stay visible
            cs.set(path_effects=[patheffects.withStroke(linewidth=2.0, foreground='black')])
        if not shared_scale:
            fig.colorbar(im, ax=ax, location='bottom', shrink=0.85, label='||s_θ − s||')
        for i, ax in enumerate(axes[:, j]):
            # orange + would vanish among orange points; black on the points panels
            plus = ax.scatter(means[:, 0], means[:, 1], marker='+', s=40, lw=1,
                              color='black' if (i == 0 and points is not None) else 'tab:orange')
            if shared_scale and i == 1:
                plus.set(path_effects=[patheffects.withStroke(linewidth=2.5, foreground='black')])
            square_axes(ax, lim)
            ax.set_xticks([])
            ax.set_yticks([])
    axes[0, 0].set_ylabel('noised distribution pₜ\n(each panel scaled to its peak)' if points is None
                          else 'samples from pₜ\n(colour = blob it came from)', fontsize=11)
    axes[1, 0].set_ylabel('score error ||s_θ − s||\n(white: pₜ at 10%, 1%, 0.1% of peak)', fontsize=11)
    if shared_scale:
        fig.colorbar(im, ax=axes[1, :].tolist(), location='bottom', shrink=0.5, aspect=40,
                     label='||s_θ − s||  (log scale, same for every panel)')
    fig.suptitle('Learned vs analytical score' if shared_scale
                 else 'Learned vs analytical score, from noise to data  →', fontsize=14)
    return _finish(fig, save_path, show)


def plot_exact_samples(data, samples, means, max_points=5000, n_links=400, lim=3.5,
                       save_path=None, show=False):
    """
    Rows: reverse SDE, probability-flow ODE.
    Columns: learned-score samples, exact-score samples (same x_T), and lines
    joining each learned sample to its exact twin (a random subset).
    The clean data is drawn faintly in orange behind the first two columns.
    """
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.8))
    d = data[:max_points]
    for row, sampler in enumerate(("sde", "ode")):
        a, b = samples[f"{sampler}_learned"], samples[f"{sampler}_exact"]
        name = 'reverse SDE' if sampler == "sde" else 'probability-flow ODE'
        for col, (x, color, which) in enumerate(((a, 'tab:blue', 'learned'),
                                                 (b, 'black', 'exact'))):
            ax = axes[row, col]
            ax.scatter(d[:, 0], d[:, 1], s=2, alpha=0.15, color='tab:orange')
            x = x[:max_points]
            ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.4, color=color)
            ax.set_title(f'{name}, {which} score')
        ax = axes[row, 2]
        idx = torch.arange(min(n_links, len(a)))
        segs = torch.stack([b[idx], a[idx]], dim=1)
        dist = (a[idx] - b[idx]).norm(dim=1)
        ax.add_collection(LineCollection(segs.numpy(), colors='tab:red', linewidths=0.6, alpha=0.6))
        ax.scatter(b[idx, 0], b[idx, 1], s=4, color='black', label='exact')
        ax.scatter(a[idx, 0], a[idx, 1], s=4, color='tab:blue', label='learned')
        ax.set_title(f'{name}: same start, learned vs exact\n'
                     f'median distance {float(dist.median()):.3f}')
        ax.legend(fontsize=8, loc='upper right')
        for ax in axes[row]:
            ax.scatter(means[:, 0], means[:, 1], marker='+', s=60, color='gray', lw=1)
            square_axes(ax, lim)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle('Samples from the learned and the exact score  (orange: clean data)')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _finish(fig, save_path, show)


def plot_exact_decode_maps(dmaps, means, disagree, save_path=None, show=False):
    """
    Noise-to-blob map (probability-flow ODE) for the learned and exact score,
    and where they differ: red = both reach a blob but not the same one,
    gray = a stray in one map only.
    disagree: {"other_blob", "stray_diff"}, N(0, I) probabilities of each region.
    """
    learned, exact = dmaps["learned"], dmaps["exact"]
    lim = float(exact["xs"][-1])
    palette = blob_palette(means)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, dm, name in ((axes[0], learned, 'learned'), (axes[1], exact, 'exact')):
        ax.imshow(palette[dm["label"]].numpy(), origin='lower', extent=[-lim, lim, -lim, lim],
                  interpolation='nearest')
        ax.set_title(f'{name} score  (stray {dm["stray_share"]:.1%})')
    lab_l, lab_x = learned["label"], exact["label"]
    rgb = torch.ones(*lab_l.shape, 3)
    rgb[(lab_l < 0) != (lab_x < 0)] = torch.tensor(STRAY_GRAY)
    rgb[(lab_l != lab_x) & (lab_l >= 0) & (lab_x >= 0)] = torch.tensor([0.85, 0.1, 0.1])
    axes[2].imshow(rgb.numpy(), origin='lower', extent=[-lim, lim, -lim, lim],
                   interpolation='nearest')
    axes[2].set_title(f'red: different blob, N(0, I) prob. {disagree["other_blob"]:.1%}\n'
                      f'gray: stray in one map only, {disagree["stray_diff"]:.1%}')
    for ax in axes:
        draw_unit_gaussian_rings(ax)
        square_axes(ax, lim)
    fig.suptitle('Which noise decodes to which blob: learned vs exact  (gray = stray)')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _finish(fig, save_path, show)


# ---------------------------------------------------------------------------
# Noise-schedule study   (results from schedule_study.py)
# One colour per schedule in every figure.
# ---------------------------------------------------------------------------

SCHEDULE_COLOR = {"linear": 'tab:blue', "constant": 'tab:green', "late": 'tab:red'}


def plot_schedule_shapes(shapes, sigma_end, save_path=None, show=False):
    """
    beta(t) and sigma(t) of each schedule; dots mark each schedule's t_min, where
    sigma_t = sigma_end (all samplers stop at the same noise level).
    shapes: {kind: {"t", "beta", "sigma", "t_log", "sigma_log", "t_min"}}
            (t_log, sigma_log: the same on a log-spaced time grid, for the right panel)
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    for kind, s in shapes.items():
        c = SCHEDULE_COLOR[kind]
        axes[0].plot(s["t"], s["beta"], color=c, lw=2, label=kind)
        axes[1].plot(s["t"], s["sigma"], color=c, lw=2, label=kind)
        axes[2].plot(s["t_log"], s["sigma_log"], color=c, lw=2, label=kind)
        axes[2].scatter([s["t_min"]], [sigma_end], color=c, zorder=3)
    axes[0].set_title('Noise rate β(t)  (same area B(T) = 10.05)')
    axes[1].set_title('Noise scale σ_t')
    axes[2].set_title(f'σ_t, log time  (dots: t_min, where σ = {sigma_end:.4f})')
    axes[2].set_xscale('log')
    axes[2].set_yscale('log')
    axes[2].set_xlim(1e-6, 1)
    for ax in axes:
        ax.set_xlabel('t')
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    return _finish(fig, save_path, show)


def _band(ax, steps, values, color, ls='-', label=None):
    """Mean line with a min-max band over seeds. values: (n_seeds, n_steps)."""
    v = torch.as_tensor(values, dtype=torch.float64)
    ax.plot(steps, v.mean(0), color=color, ls=ls, lw=2, label=label)
    if v.shape[0] > 1:
        ax.fill_between(steps, v.min(0).values, v.max(0).values, color=color, alpha=0.15)


def plot_schedule_convergence(by_kind, save_path=None, show=False):
    """
    Checkpoint metrics vs training step, per schedule (mean and min-max over seeds).
    Rows: reverse SDE, probability-flow ODE. Columns: distance to the exact-score
    twin sample, mean log p_0 (dotted: that schedule's exact-score sampler), blob
    spread / true std. Last column: relative score error averaged over noise levels.
    by_kind: {kind: [history.pt dicts, one per seed]}
    """
    fig, axes = plt.subplots(2, 4, figsize=(20, 8.5))
    for kind, runs in by_kind.items():
        if not runs:
            continue
        c = SCHEDULE_COLOR[kind]
        steps = runs[0]["steps"]
        std = runs[0]["config"]["component_std"]
        for row, sampler in enumerate(("sde", "ode")):
            get = lambda key: [[h[sampler][key] for h in r["history"]] for r in runs]
            _band(axes[row, 0], steps, get("twin"), c, label=kind)
            _band(axes[row, 1], steps, get("log_p0"), c, label=kind)
            ref = sum(r["ref_metrics"][sampler]["log_p0"] for r in runs) / len(runs)
            axes[row, 1].axhline(ref, color=c, ls=':', lw=1.5)
            _band(axes[row, 2], steps, [[v / std for v in s] for s in get("blob_std")], c,
                  label=kind)
        rel = [[float(h["rel_err"].mean()) for h in r["history"]] for r in runs]
        _band(axes[0, 3], steps, rel, c, label=kind)
        rel_small = [[float(h["rel_err"][:4].mean()) for h in r["history"]] for r in runs]
        _band(axes[1, 3], steps, rel_small, c, label=kind)
    for row, name in enumerate(("reverse SDE", "probability-flow ODE")):
        axes[row, 0].set_title(f'{name}: median distance to exact twin')
        axes[row, 0].set_yscale('log')
        axes[row, 1].set_title(f'{name}: mean log p₀ of samples\n(dotted: exact score, same schedule)')
        axes[row, 1].set_ylim(-2.6, -1.6)
        axes[row, 2].set_title(f'{name}: blob spread ÷ true std')
        axes[row, 2].axhline(1, color='black', ls=':', lw=1)
        axes[row, 2].set_ylim(0.9, 1.6)
    axes[0, 3].set_title('Relative score error, mean over\nall 16 noise levels')
    axes[1, 3].set_title('Relative score error, mean over\nthe 4 lowest noise levels (σ < 0.04)')
    for ax in axes[:, 3]:
        ax.set_yscale('log')
    for ax in axes.flat:
        ax.set_xlabel('training step')
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)
    fig.suptitle('Convergence to the exact solution, per noise schedule  (band: range over seeds)')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _finish(fig, save_path, show)


def plot_learning_order(one_per_kind, save_path=None, show=False):
    """
    What is learned when: relative score error (log colour) at each noise level
    sigma (y) and training step (x), one panel per schedule, shared colour scale.
    one_per_kind: {kind: history.pt dict}
    """
    import matplotlib.colors as mcolors
    kinds = list(one_per_kind)
    mats = {k: torch.stack([h["rel_err"] for h in r["history"]], dim=1)
            for k, r in one_per_kind.items()}
    all_v = torch.cat([m.flatten() for m in mats.values()])
    norm = mcolors.LogNorm(vmin=max(float(all_v.min()), 1e-5), vmax=float(all_v.max()))
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.5 * len(kinds), 4.6), squeeze=False)
    for ax, k in zip(axes[0], kinds):
        r = one_per_kind[k]
        sig = r["sigma_levels"]
        im = ax.pcolormesh(r["steps"], sig, mats[k].numpy(), norm=norm, cmap='magma',
                           shading='nearest')
        ax.set_yscale('log')
        ax.set_xlabel('training step')
        ax.set_ylabel('noise level σ_t')
        ax.set_title(f'{k} schedule')
    fig.colorbar(im, ax=axes[0].tolist(), label='relative score error E||s_θ − s||² / E||s||²')
    fig.suptitle('What the network learns when: score error by noise level over training')
    return _finish(fig, save_path, show)


def plot_schedule_samples(one_per_kind, max_points=2000, lim=3.5, save_path=None, show=False):
    """
    Final samples per schedule (columns). Rows: exact-score ODE (reference),
    learned reverse SDE, learned probability-flow ODE.
    """
    kinds = list(one_per_kind)
    fig, axes = plt.subplots(3, len(kinds), figsize=(4.2 * len(kinds), 12.5), squeeze=False)
    for col, k in enumerate(kinds):
        r = one_per_kind[k]
        last = r["history"][-1]
        rows = [(r["ref_samples"]["ode"], 'black', 'exact score, ODE', r["ref_metrics"]["ode"]),
                (last["sde_samples"], 'tab:blue', 'learned, reverse SDE', last["sde"]),
                (last["ode_samples"], 'tab:purple', 'learned, prob.-flow ODE', last["ode"])]
        for row, (x, color, name, m) in enumerate(rows):
            ax = axes[row, col]
            x = x[:max_points]
            ax.scatter(x[:, 0], x[:, 1], s=2, alpha=0.45, color=color)
            ax.set_title(f'{k}: {name}\nnear blob {m["near_blob"]:.1%}, log p₀ {m["log_p0"]:.2f}',
                         fontsize=10)
            square_axes(ax, lim)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle('Final samples (30k steps) per noise schedule')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _finish(fig, save_path, show)


# ---------------------------------------------------------------------------
# Experiments with the exact score   (results from exact_experiments.py)
# SDE is blue, ODE purple; exact score solid/black, learned dashed where both appear.
# ---------------------------------------------------------------------------

def plot_sweep_exact(param, rows, max_points=3000, lim=3.5, save_path=None, show=False):
    """
    Exact-score vs learned samples for every value of a sweep (columns).
    Rows: exact SDE, learned SDE, exact ODE, learned ODE. Titles: near-blob share,
    blob spread / true std, and angular contrast (lumpiness of the ring; the
    clean data's value is in the column header).
    """
    order = [("sde_exact", 'black', 'exact score, SDE'), ("sde_learned", 'tab:blue', 'learned, SDE'),
             ("ode_exact", 'black', 'exact score, ODE'), ("ode_learned", 'tab:purple', 'learned, ODE')]
    fig, axes = plt.subplots(4, len(rows), figsize=(3.9 * len(rows), 16), squeeze=False)
    for col, e in enumerate(rows):
        for row, (key, color, name) in enumerate(order):
            ax = axes[row, col]
            x = e[key][:max_points]
            ax.scatter(x[:, 0], x[:, 1], s=1.5, alpha=0.4, color=color)
            ax.scatter(e["means"][:, 0], e["means"][:, 1], marker='+', s=30, color='tab:orange', lw=1)
            q = e[key + "_q"]
            head = (f'{param} = {e["value"]}  (data contrast {e["data_q"]["contrast"]:.1f})\n'
                    if row == 0 else '')
            ax.set_title(f'{head}{name}\nnear {q["near_blob"]:.1%}, spread ×{q["spread_ratio"]:.2f}, '
                         f'contrast {q["contrast"]:.1f}', fontsize=9)
            square_axes(ax, lim)
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f'Exact score vs learned network, {param} sweep  (+ = true centres; '
                 f'contrast = density at blob angles ÷ between blobs)')
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    return _finish(fig, save_path, show)


def _mean_over(per_field, sampler, key):
    return sum(p[sampler][key] for p in per_field) / len(per_field)


def plot_robustness(res, save_path=None, show=False):
    """
    Exact score with a controlled error, reverse SDE vs probability-flow ODE.
    Top row: error = delta * g(x), a smooth random field (mean over fields);
             vertical lines: the trained networks' actual RMS error.
    Bottom-left/middle: error = delta * eps* (over/under-confident score).
    Bottom-right: an error applied only in one band of noise levels (the field
    error at delta = 0.2, and a score 10% too weak): which part of the reverse
    process is sensitive.
    """
    fig, axes = plt.subplots(2, 4, figsize=(22, 9))
    style = {"sde": dict(color='tab:blue', marker='o', label='reverse SDE'),
             "ode": dict(color='tab:purple', marker='s', label='probability-flow ODE')}
    deltas = sorted(res["field"])
    for s in ("sde", "ode"):
        axes[0, 0].plot(deltas, [_mean_over(res["field"][d], s, "log_p0") for d in deltas], **style[s])
        axes[0, 1].plot(deltas, [_mean_over(res["field"][d], s, "near_blob") for d in deltas], **style[s])
        axes[0, 2].plot(deltas[1:], [_mean_over(res["field"][d], s, "twin") for d in deltas[1:]], **style[s])
    for ax in axes[0]:
        for i, (name, v) in enumerate(res["network_rms_error"].items()):
            ax.axvline(v, color='gray', ls=':', lw=1.2)
            ax.annotate('10k net' if '30k' not in name else '30k net', (v, 1), xycoords=('data', 'axes fraction'),
                        xytext=(2, -12 - 11 * i), textcoords='offset points', fontsize=8, color='gray')
        ax.set_xlabel('field error size δ (RMS, noise units)')
    axes[0, 2].xaxis.set_minor_formatter(plt.NullFormatter())
    axes[0, 0].axhline(res["data_logp"], color='tab:orange', ls='--', lw=1, label='clean data')
    axes[0, 0].set_title('Smooth random field error: mean log p₀')
    axes[0, 1].set_title('Smooth random field error: near-blob share')
    axes[0, 2].set_title('Smooth random field error: median distance\nto the error-free sample (same start)')
    axes[0, 2].set_xscale('log')
    axes[0, 2].set_yscale('log')

    sc = sorted(res["scale"])
    for s in ("sde", "ode"):
        axes[1, 0].plot(sc, [res["scale"][d][s]["log_p0"] for d in sc], **style[s])
        axes[1, 1].plot(sc, [res["scale"][d][s]["spread_ratio"] for d in sc], **style[s])
    axes[1, 0].axhline(res["data_logp"], color='tab:orange', ls='--', lw=1, label='clean data')
    axes[1, 0].set_title('Scaled score ε̂ = (1 + δ) ε*: mean log p₀')
    axes[1, 1].set_title('Scaled score: blob spread ÷ true std')
    axes[1, 1].axhline(1, color='black', ls=':', lw=1)
    for ax in axes[1, :2]:
        ax.set_xlabel('δ  (< 0: score too weak, > 0: too strong)')

    labels = list(res["band"])
    xpos = torch.arange(len(labels)).float()
    panels = [(axes[1, 2], "band", "log_p0", 'Field error δ = 0.2 in one band of σ only:\n'
               'change in mean log p₀ (more negative = worse)'),
              (axes[1, 3], "band_scale_-0.1", "spread_ratio", 'Score 10% too weak in one band of σ only:\n'
               'change in blob spread ÷ true std (> 0 = blobs too wide)')]
    for ax, key, metric, title in panels:
        if key not in res:
            ax.set_visible(False)
            continue
        base = {s: (res["exact_logp"][s] if metric == "log_p0" else 1.0) for s in ("sde", "ode")}
        for i, s in enumerate(("sde", "ode")):
            vals = [_mean_over(res[key][b], s, metric) for b in labels]
            ax.bar(xpos + (i - 0.5) * 0.38, [v - base[s] for v in vals], width=0.38,
                   color=style[s]["color"], label=style[s]["label"])
        ax.set_xticks(xpos, labels, fontsize=8)
        ax.axhline(0, color='black', lw=0.8)
        ax.set_title(title, fontsize=10)
    axes[0, 3].set_visible(False)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle('Which sampler tolerates score error better?  (exact score + controlled error)')
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return _finish(fig, save_path, show)


def plot_error_vs_quality(scatter, save_path=None, show=False):
    """
    One point per saved run: excess noise-prediction error E||eps_theta - eps*||^2 (x, log)
    against the gap in mean log p_0 to the exact-score sampler (SDE, ODE), and the
    ODE twin distance. Colour = which sweep/experiment the run belongs to.
    """
    rows = scatter["rows"]
    groups = sorted({r["group"] for r in rows})
    cmap = plt.get_cmap('tab10')
    colors = {g: cmap(i % 10) for i, g in enumerate(groups)}
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, key, title in ((axes[0], "sde_gap", 'reverse SDE: log p₀ gap to exact score'),
                           (axes[1], "ode_gap", 'prob.-flow ODE: log p₀ gap to exact score'),
                           (axes[2], "ode_twin", 'prob.-flow ODE: median distance to exact twin')):
        for g in groups:
            sel = [r for r in rows if r["group"] == g]
            ax.scatter([r["excess"] for r in sel], [r[key] for r in sel], s=40, color=colors[g],
                       label=g, edgecolor='white', linewidth=0.5)
        ax.set_xscale('log')
        if key == "ode_twin":
            ax.set_yscale('log')
        else:
            ax.set_yscale('symlog', linthresh=0.05)
            ax.axhline(0, color='black', lw=0.8)
        ax.set_xlabel('excess error E||ε_θ − ε*||²  (training t distribution)')
        ax.set_title(f'{title}\nSpearman ρ = {scatter["spearman_" + key]:.2f}')
        ax.grid(alpha=0.3, which='both')
    axes[2].legend(fontsize=8, loc='upper left')
    fig.suptitle(f'Score error predicts sample quality  ({len(rows)} trained models)')
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _finish(fig, save_path, show)


def plot_step_count(res, save_path=None, show=False):
    """Sample quality vs number of Euler steps; exact score solid, learned dashed/dotted."""
    steps = res["steps"]
    ls = {"exact": '-', "learned, 10k steps": '--', "learned, 30k steps": ':'}
    color = {"sde": 'tab:blue', "ode": 'tab:purple'}
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for label, per in res["results"].items():
        for s, qs in per.items():
            kw = dict(color=color[s], ls=ls[label], marker='o', ms=3.5, lw=1.8,
                      label=f'{"SDE" if s == "sde" else "ODE"}, {label}')
            axes[0].plot(steps, [q["log_p0"] for q in qs], **kw)
            axes[1].plot(steps, [q["spread_ratio"] for q in qs], **kw)
            axes[2].plot(steps, [q["near_blob"] for q in qs], **kw)
    axes[0].axhline(res["data_logp"], color='tab:orange', lw=1, label='clean data')
    axes[0].set_ylim(max(axes[0].get_ylim()[0], -4), None)
    axes[0].set_title('mean log p₀ of samples')
    axes[1].set_title('blob spread ÷ true std')
    axes[1].axhline(1, color='black', ls=':', lw=1)
    axes[1].set_ylim(0.9, min(axes[1].get_ylim()[1], 2.5))
    axes[2].set_title('near-blob share')
    for ax in axes:
        ax.set_xscale('log')
        ax.set_xlabel('number of sampling steps')
        ax.grid(alpha=0.3, which='both')
    axes[0].legend(fontsize=7.5)
    fig.suptitle('How many sampling steps are needed?  (Euler steps from t = 1 to t_min)')
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return _finish(fig, save_path, show)


def plot_marginal_distance(res, save_path=None, show=False):
    """
    Total-variation distance between the sampler's particle cloud at time t and
    the exact p_t, along the reverse process (sampling runs right to left in t).
    Gray: the same distance for true samples of p_t (finite-sample noise floor).
    """
    t = res["times"]
    color = {"sde": 'tab:blue', "ode": 'tab:purple'}
    ls = {"exact": '-', "learned, 10k steps": '--', "learned, 30k steps": ':'}
    fig, ax = plt.subplots(figsize=(9, 5))
    for (label, s), tv in res["tv"].items():
        ax.plot(t, tv, color=color[s], ls=ls[label], marker='o', ms=3.5, lw=1.8,
                label=f'{"SDE" if s == "sde" else "ODE"}, {label}')
    ax.plot(t, res["floor"], color='gray', lw=2.5, alpha=0.6,
            label=f'true samples of p_t (noise floor, n = {res["n"]})')
    ax.set_xscale('log')
    ax.invert_xaxis()
    ax.set_xlabel('t  (sampling runs left → right, from noise to data)')
    ax.set_ylabel('total variation distance to exact p_t')
    ax.set_title('Does the sampler follow the exact marginals p_t along the way?')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _finish(fig, save_path, show)


# ---------------------------------------------------------------------------
# Inside the network: which units work at which noise level
# (results from layer_analysis.py; x axes are the noise level sigma_t, log scale)
# ---------------------------------------------------------------------------

LAYER_COLOR = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']


def _sorted_by_preferred_sigma(mat, sig):
    """Sort rows (units) by the activity-weighted mean log sigma; silent units last."""
    w = mat.clamp_min(0)
    tot = w.sum(1)
    pref = (w * torch.log(sig)[None, :]).sum(1) / tot.clamp_min(1e-12)
    pref[tot <= 1e-12] = float('inf')
    return mat[pref.argsort()]


def plot_layer_activity(res, save_path=None, show=False):
    """
    Top: for each layer, the fraction of points on which each unit is active (ReLU > 0)
         at each noise level; units sorted by the noise level they prefer.
    Bottom: similarity (cosine) of the layer's activity pattern between noise levels;
         blocks = ranges of noise levels that use the same units.
    """
    sig = res["sigma"].flatten()
    L = len(res["activity"])
    fig, axes = plt.subplots(2, L, figsize=(5.2 * L, 9.5), squeeze=False)
    ext = [math.log10(float(sig[0])), math.log10(float(sig[-1]))]
    for l, a in enumerate(res["activity"]):
        ax = axes[0, l]
        mat = _sorted_by_preferred_sigma(a["active"], sig)
        im = ax.imshow(mat.numpy(), aspect='auto', cmap='viridis', vmin=0, vmax=1,
                       extent=[ext[0], ext[1], mat.shape[0], 0], interpolation='nearest')
        ax.set_xlabel('log₁₀ σ_t')
        ax.set_ylabel('unit (sorted by preferred noise level)')
        ax.set_title(f'layer {l + 1}: active fraction per unit')
        ax2 = axes[1, l]
        im2 = ax2.imshow(a["similarity"].numpy(), cmap='magma', vmin=0, vmax=1, origin='lower',
                         extent=[ext[0], ext[1], ext[0], ext[1]])
        ax2.set_xlabel('log₁₀ σ_t')
        ax2.set_ylabel('log₁₀ σ_t')
        ax2.set_title(f'layer {l + 1}: same units active at both levels?')
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label='active fraction')
    fig.colorbar(im2, ax=axes[1].tolist(), shrink=0.8, label='cosine similarity')
    fig.suptitle(f'Which units are active at which noise level  ({res["run"]})')
    return _finish(fig, save_path, show)


def plot_layer_time_coding(res, save_path=None, show=False):
    """
    Left: per unit, the share of its activation variance explained by the noise
          level alone (0 = responds only to position x, 1 = only to time).
    Right: how well log sigma_t can be read out linearly from each layer (test R^2).
    """
    L = len(res["coding"])
    fig, (ax_h, ax_b) = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={'width_ratios': [1.6, 1]})
    bins = torch.linspace(0, 1, 21)
    for l, c in enumerate(res["coding"]):
        v = c["time_share"]
        v = v[~torch.isnan(v)]
        ax_h.hist(v.numpy(), bins=bins.numpy(), histtype='step', lw=2, color=LAYER_COLOR[l],
                  label=f'layer {l + 1} (median {float(v.median()):.2f}, {c["dead"]} dead units)')
    ax_h.set_xlabel('share of unit variance explained by noise level')
    ax_h.set_ylabel('number of units')
    ax_h.set_title('Do units code for time or for position?')
    ax_h.legend(fontsize=9)
    ax_h.grid(alpha=0.3)
    r2 = [c["probe_r2"] for c in res["coding"]]
    ax_b.bar(range(1, L + 1), r2, color=LAYER_COLOR[:L])
    for i, v in enumerate(r2):
        ax_b.annotate(f'{v:.3f}', (i + 1, v), xytext=(0, 3), textcoords='offset points', ha='center')
    ax_b.set_ylim(0, 1.08)
    ax_b.set_xticks(range(1, L + 1), [f'layer {l + 1}' for l in range(L)])
    ax_b.set_title('Linear probe: predict log σ_t from the layer (test R²)')
    ax_b.grid(alpha=0.3, axis='y')
    fig.tight_layout()
    return _finish(fig, save_path, show)


def plot_layer_ablation(res, save_path=None, show=False):
    """
    Zero one unit at a time, measure the increase in relative score error at each
    noise level (against the exact score).
    Top: one heatmap per layer (units sorted by the noise level where they matter).
    Bottom-left: the unablated network's relative error, and each layer's summed
    ablation damage, vs noise level. Bottom-right: each layer's share of the damage.
    """
    sig = res["sigma"].flatten()
    L = len(res["ablation"])
    fig = plt.figure(figsize=(5.2 * L, 10))
    gs = fig.add_gridspec(2, L * 2)
    import matplotlib.colors as mcolors
    allv = torch.cat([d.clamp_min(0).flatten() for d in res["ablation"]])
    vmax = float(torch.quantile(allv[allv > 0], 0.99)) if (allv > 0).any() else 1.0
    norm = mcolors.LogNorm(vmin=vmax * 1e-4, vmax=vmax)
    ext = [math.log10(float(sig[0])), math.log10(float(sig[-1]))]
    for l, d in enumerate(res["ablation"]):
        ax = fig.add_subplot(gs[0, 2 * l:2 * l + 2])
        mat = _sorted_by_preferred_sigma(d.clamp_min(0), sig).clamp_min(vmax * 1e-4)
        im = ax.imshow(mat.numpy(), aspect='auto', cmap='magma', norm=norm,
                       extent=[ext[0], ext[1], mat.shape[0], 0], interpolation='nearest')
        ax.set_xlabel('log₁₀ σ_t')
        ax.set_ylabel('unit (sorted by where it matters)')
        ax.set_title(f'layer {l + 1}: Δ error when one unit is removed', fontsize=10)
    fig.colorbar(im, ax=fig.axes[:L], shrink=0.8, label='Δ relative score error')
    ax_l = fig.add_subplot(gs[1, :L])
    ax_l.plot(sig, res["base_err"], color='black', lw=2.5, label='full network: relative score error')
    damage = [d.clamp_min(0).sum(0) for d in res["ablation"]]
    for l, dm in enumerate(damage):
        ax_l.plot(sig, dm, color=LAYER_COLOR[l], lw=2, label=f'layer {l + 1}: summed Δ over its units')
    ax_l.set_xscale('log')
    ax_l.set_yscale('log')
    ax_l.set_xlabel('noise level σ_t')
    ax_l.set_title('Error, and damage from removing units, by noise level')
    ax_l.grid(alpha=0.3, which='both')
    ax_l.legend(fontsize=8)
    ax_r = fig.add_subplot(gs[1, L:])
    stack = torch.stack(damage)
    share = stack / stack.sum(0, keepdim=True).clamp_min(1e-12)
    ax_r.stackplot(sig.numpy(), share.numpy(), colors=LAYER_COLOR[:L],
                   labels=[f'layer {l + 1}' for l in range(L)], alpha=0.85)
    ax_r.set_xscale('log')
    ax_r.set_ylim(0, 1)
    ax_r.set_xlabel('noise level σ_t')
    ax_r.set_title("Each layer's share of the ablation damage")
    ax_r.legend(fontsize=8, loc='upper left')
    fig.suptitle(f'Which units matter at which noise level  ({res["run"]})')
    return _finish(fig, save_path, show)


def plot_layer_schedules(results, save_path=None, show=False):
    """
    How the noise schedule changes which parts of the network do the work.
    results: {kind: [layer_analysis result dicts, one per seed]}; curves are seed means.
    Row 1: each layer's share of the single-unit ablation damage vs noise level.
    Row 2: how many units of each layer are active (summed active fraction) vs noise level.
    Row 3: layer-2 similarity of active units between noise levels (seed 0): regimes.
    Row 4: dead units, median time share and linear-probe R^2 per layer.
    """
    kinds = list(results)
    L = len(results[kinds[0]][0]["ablation"])
    fig, axes = plt.subplots(4, 3, figsize=(17, 20), layout='constrained')
    for col, kind in enumerate(kinds):
        runs = results[kind]
        sig = runs[0]["sigma"].flatten()
        shares = []
        for r in runs:
            dmg = torch.stack([d.clamp_min(0).sum(0) for d in r["ablation"]])
            shares.append(dmg / dmg.sum(0, keepdim=True).clamp_min(1e-12))
        share = torch.stack(shares).mean(0)
        ax = axes[0, col]
        ax.stackplot(sig.numpy(), share.numpy(), colors=LAYER_COLOR[:L],
                     labels=[f'layer {l + 1}' for l in range(L)], alpha=0.85)
        ax.set_xscale('log')
        ax.set_ylim(0, 1)
        ax.set_title(f'{kind}: share of ablation damage per layer')
        ax.legend(fontsize=8, loc='lower left')
        ax = axes[1, col]
        for l in range(L):
            active = torch.stack([r["activity"][l]["active"].sum(0) for r in runs])
            ax.plot(sig, active.mean(0), color=LAYER_COLOR[l], lw=2, label=f'layer {l + 1}')
            ax.fill_between(sig.numpy(), active.min(0).values.numpy(), active.max(0).values.numpy(),
                            color=LAYER_COLOR[l], alpha=0.15)
        ax.set_xscale('log')
        ax.set_ylim(0, None)
        ax.set_title(f'{kind}: active units per layer (of 128)')
        ax.legend(fontsize=8)
        ax = axes[2, col]
        lo, hi = math.log10(float(sig[0])), math.log10(float(sig[-1]))
        im = ax.imshow(runs[0]["activity"][1]["similarity"].numpy(), cmap='magma', vmin=0, vmax=1,
                       origin='lower', extent=[lo, hi, lo, hi])
        ax.set_title(f'{kind}: layer 2 unit overlap between σ levels')
        ax.set_xlabel('log₁₀ σ_t')
        ax.set_ylabel('log₁₀ σ_t')
        for ax in axes[:2, col]:
            ax.set_xlabel('noise level σ_t')
            ax.grid(alpha=0.3, which='both')
    fig.colorbar(im, ax=axes[2].tolist(), shrink=0.8, label='cosine similarity')

    width = 0.8 / len(kinds)
    xpos = torch.arange(1, L + 1).float()
    metrics = [("dead units", lambda c: c["dead"]),
               ("median time share of unit variance", lambda c: float(torch.nan_to_num(
                   c["time_share"], nan=0.0)[c["time_share"] > 0].median())),
               ("linear probe R² for log σ_t", lambda c: c["probe_r2"])]
    for ax, (title, fn) in zip(axes[3], metrics):
        for i, kind in enumerate(kinds):
            vals = torch.tensor([[fn(r["coding"][l]) for l in range(L)] for r in results[kind]],
                                dtype=torch.float64)
            ax.bar(xpos + (i - (len(kinds) - 1) / 2) * width, vals.mean(0), width=width,
                   color=SCHEDULE_COLOR[kind], label=kind,
                   yerr=[(vals.mean(0) - vals.min(0).values).numpy(),
                         (vals.max(0).values - vals.mean(0)).numpy()], capsize=3)
        ax.set_xticks(xpos, [f'layer {l + 1}' for l in range(L)])
        ax.set_title(f'{title}\n(mean, range over seeds)')
        ax.grid(alpha=0.3, axis='y')
        ax.legend(fontsize=8)
    axes[3, 2].set_ylim(0.8, 1.01)
    fig.suptitle('How the noise schedule changes what each layer does  (30k-step networks, 3 seeds)',
                 fontsize=14)
    return _finish(fig, save_path, show)


def animate_layer_activations(data, title='', hold_frames=12, interval=120, dpi=70,
                              save_path=None, show=False):
    """
    GIF of the hidden layers during reverse-SDE sampling (data from
    activation_animation.collect). See activation_animation.py for what each row shows.
    """
    from matplotlib.animation import FuncAnimation

    frames = data["frames"]
    lim = data["lim"]
    L = len(frames[0]["active_count"])
    F = len(frames)
    fig, axes = plt.subplots(3, L, figsize=(5 * L, 15), layout='constrained')

    # Top row: particles, noise-prediction arrows, noise level.
    ax_p, ax_q, ax_s = axes[0, 0], axes[0, 1], axes[0, 2]
    p0 = frames[0]["particles"]
    scat = ax_p.scatter(p0[:, 0], p0[:, 1], s=2, alpha=0.6, c=data["end_angle"], **ANGLE_COLOR)
    square_axes(ax_p, lim)
    ax_p.set_xticks([])
    ax_p.set_yticks([])
    ax_p.set_title('particles (colour = blob they end in)')
    q = data["qpts"]
    e0 = -frames[0]["eps_q"]
    quiv = ax_q.quiver(q[:, 0], q[:, 1], e0[:, 0], e0[:, 1], color='black', scale=40, width=0.004)
    part_q = ax_q.scatter(p0[:, 0], p0[:, 1], s=1, alpha=0.15, color='tab:orange')
    square_axes(ax_q, lim)
    ax_q.set_xticks([])
    ax_q.set_yticks([])
    ax_q.set_title('network output: −ε̂(x, t) (points toward data)')
    sig_all = data["sigma_path"]
    ax_s.plot(torch.arange(len(sig_all)), sig_all, color='gray')
    marker = ax_s.scatter([0], [float(sig_all[0])], color='tab:red', s=60, zorder=3)
    ax_s.set_yscale('log')
    ax_s.set_xlabel('sampling step')
    ax_s.set_ylabel('noise level σ_t')
    ax_s.set_title('progress of sampling')
    ax_s.grid(alpha=0.3, which='both')
    sig_frames = torch.tensor([f["sigma"] for f in frames])
    step_of = [int((sig_all - s).abs().argmin()) for s in sig_frames]

    # Middle row: active-unit counts over the plane.
    ims, dots = [], []
    for l in range(L):
        ax = axes[1, l]
        vmax = max(float(f["active_count"][l].max()) for f in frames)
        ims.append(ax.imshow(frames[0]["active_count"][l].numpy(), origin='lower', cmap='viridis',
                             vmin=0, vmax=vmax, extent=[-lim, lim, -lim, lim],
                             interpolation='nearest'))
        dots.append(ax.scatter(p0[:1000, 0], p0[:1000, 1], s=1, color='white', alpha=0.35))
        square_axes(ax, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f'layer {l + 1}: number of active units at each point')
        fig.colorbar(ims[-1], ax=ax, shrink=0.8)

    # Bottom row: per-unit mean activation over particles, filling in over time.
    rasters, full = [], []
    for l in range(L):
        M = torch.stack([f["unit_mean"][l] for f in frames], dim=1)        # (units, F)
        peak = M.max(1).values
        order_key = M.argmax(1).float()
        order_key[peak <= 1e-8] = F + 1                                    # silent units last
        M = M[order_key.argsort()]
        M = M / M.max(1, keepdim=True).values.clamp_min(1e-8)              # each unit to [0, 1]
        full.append(M)
        ax = axes[2, l]
        shown = torch.full_like(M, float('nan'))
        shown[:, 0] = M[:, 0]
        rasters.append(ax.imshow(shown.numpy(), aspect='auto', cmap='magma', vmin=0, vmax=1,
                                 interpolation='nearest',
                                 extent=[math.log10(float(sig_frames[0])),
                                         math.log10(float(sig_frames[-1])), M.shape[0], 0]))
        ax.set_xlabel('log₁₀ σ_t  (sampling runs left → right)')
        ax.set_ylabel('unit (sorted by when it is most active)')
        ax.set_title(f'layer {l + 1}: mean activation over particles\n(each unit scaled to its own max)')
    sup = fig.suptitle('')

    def update(k):
        f = frames[k]
        p = f["particles"]
        scat.set_offsets(p.numpy())
        e = -f["eps_q"]
        quiv.set_UVC(e[:, 0], e[:, 1])
        part_q.set_offsets(p.numpy())
        marker.set_offsets([[step_of[k], f["sigma"]]])
        for l in range(L):
            ims[l].set_data(f["active_count"][l].numpy())
            dots[l].set_offsets(p[:1000].numpy())
            shown = torch.full_like(full[l], float('nan'))
            shown[:, :k + 1] = full[l][:, :k + 1]
            rasters[l].set_data(shown.numpy())
        sup.set_text(f'Inside the network while sampling — {title}\n'
                     f't = {f["t"]:.4f}   σ_t = {f["sigma"]:.3f}')
        return ()

    seq = list(range(F)) + [F - 1] * hold_frames
    anim = FuncAnimation(fig, update, frames=seq, interval=interval, blit=False)
    if save_path is not None:
        anim.save(save_path, writer='pillow', dpi=dpi)
    if show:
        plt.show()
    return anim


# ---------------------------------------------------------------------------
# Capacity study (capacity_study.py): width x depth vs the exact score
# ---------------------------------------------------------------------------

def _capacity_grid(table, widths, depths, key, transform=lambda v: v):
    """(len(depths), len(widths)) array of table[(w, d)][key] means; NaN where missing."""
    import numpy as np
    grid = np.full((len(depths), len(widths)), np.nan)
    for i, d in enumerate(depths):
        for j, w in enumerate(widths):
            if (w, d) in table:
                v = table[(w, d)][key]
                grid[i, j] = transform(v[0] if isinstance(v, tuple) else v)
    return grid


def plot_capacity_heatmaps(table, widths, depths, tol, save_path=None, show=False):
    """
    Width (x) by depth (y) maps, means over seeds:
        excess E||eps_theta - eps*||^2 (log colour), log p_0 gap to the exact-score
        samples for the ODE and the SDE, and the share of ODE twins (same x_T as
        the exact sampler) that end at a different blob.
    Black boxes: configurations counted as solved (see capacity_study.py).
    """
    import numpy as np
    panels = [
        ("excess", "excess  E||ε_θ − ε*||²", lambda v: v, "{:.4f}", True),
        ("ode_dlogp", f"ODE: log p₀ gap to exact (nats, tol {tol['logp']})", lambda v: v, "{:.2f}", False),
        ("sde_dlogp", f"SDE: log p₀ gap to exact (nats, tol {tol['logp']})", lambda v: v, "{:.2f}", False),
        ("ode_other", "ODE twin ends at a different blob (%)", lambda v: 100 * v, "{:.1f}", False),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    for ax, (key, title, tf, fmt, log) in zip(axes.flat, panels):
        grid = _capacity_grid(table, widths, depths, key, tf)
        from matplotlib.colors import LogNorm, Normalize
        finite = grid[np.isfinite(grid)]
        if log:
            norm = LogNorm(vmin=max(finite.min(), 1e-5), vmax=finite.max())
        else:
            # log p0 gaps of bad nets run into the thousands (a few samples far
            # from every blob); clip the colour so the region near the tolerance
            # stays readable. The printed numbers are not clipped.
            vmax = min(finite.max(), 10 * tol["logp"]) if key.endswith("dlogp") else finite.max()
            norm = Normalize(vmin=min(0.0, finite.min()), vmax=vmax, clip=True)
        im = ax.imshow(grid, origin='lower', cmap='magma_r', norm=norm, aspect='auto')
        fig.colorbar(im, ax=ax, shrink=0.85)
        for i, d in enumerate(depths):
            for j, w in enumerate(widths):
                if not np.isfinite(grid[i, j]):
                    continue
                v = norm(grid[i, j])
                txt = fmt.format(grid[i, j]) if abs(grid[i, j]) < 100 else f"{grid[i, j]:.0f}"
                ax.text(j, i, txt, ha='center', va='center', fontsize=8,
                        color='white' if v > 0.55 else 'black')
                if table[(w, d)]["solved"]:
                    ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False,
                                               edgecolor='tab:green', lw=2.5))
        ax.set_xticks(range(len(widths)), [str(w) for w in widths])
        ax.set_yticks(range(len(depths)), [str(d) for d in depths])
        ax.set_xlabel('hidden width')
        ax.set_ylabel('hidden layers')
        ax.set_title(title, fontsize=11)
    fig.suptitle('Network size vs the exact score (green box: matches exact-score sampling within tolerance)',
                 fontsize=12)
    fig.tight_layout()
    return _finish(fig, save_path, show)


def plot_capacity_vs_params(table, widths, depths, tol, save_path=None, show=False):
    """
    Same metrics against parameter count, one line per depth (points = widths),
    error bars = std over seeds. Shows whether depth or width buys more accuracy
    per parameter.
    """
    cmap = plt.get_cmap('viridis')
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    specs = [("excess", "excess  E||ε_θ − ε*||²", True, None),
             ("ode_dlogp", "ODE: log p₀ gap to exact (nats)", False, tol["logp"]),
             ("sde_dlogp", "SDE: log p₀ gap to exact (nats)", False, tol["logp"])]
    for ax, (key, title, log, line) in zip(axes, specs):
        for k, d in enumerate(depths):
            pts = [(table[(w, d)]["n_params"], *table[(w, d)][key]) for w in widths if (w, d) in table]
            if not pts:
                continue
            p, m, s = zip(*pts)
            ax.errorbar(p, m, yerr=s, marker='o', ms=4, capsize=2, lw=1.6,
                        color=cmap(k / max(1, len(depths) - 1)), label=f'{d} layer' + ('s' if d > 1 else ''))
        if line is not None:
            ax.axhline(line, color='black', ls='--', lw=1, label=f'tolerance {line}')
            ax.axhline(0, color='gray', lw=0.8)
        ax.set_xscale('log')
        if log:
            ax.set_yscale('log')
        else:   # gaps span 0.01 .. 1e4 nats: linear near the tolerance, log beyond
            ax.set_yscale('symlog', linthresh=line)
            ax.set_ylim(bottom=-line)   # a gap below 0 is seed noise: the learned sampler is not better
        ax.set_xlabel('parameters (log scale)')
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.3, which='both')
    axes[0].legend(fontsize=9)
    axes[1].legend(fontsize=9)
    fig.tight_layout()
    return _finish(fig, save_path, show)


def plot_capacity_error_over_time(table, widths, depths, ref_depth, ref_width,
                                  save_path=None, show=False):
    """
    Relative score error E||s_theta - s||^2 / E||s||^2 vs t (mean over seeds).
    Left: all widths at depth ref_depth. Right: all depths at width ref_width.
    Where on the noise scale extra capacity is spent.
    """
    cmap = plt.get_cmap('viridis')
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(14, 4.8), sharey=True)

    def curve(w, d):
        runs = table[(w, d)]["runs"]
        return runs[0]["curves"]["times"], torch.stack([r["curves"]["rel_score"] for r in runs]).mean(0)

    for k, w in enumerate(widths):
        if (w, ref_depth) in table:
            ax_l.plot(*curve(w, ref_depth), lw=1.8, color=cmap(k / max(1, len(widths) - 1)),
                      label=f'width {w}')
    for k, d in enumerate(depths):
        if (ref_width, d) in table:
            ax_r.plot(*curve(ref_width, d), lw=1.8, color=cmap(k / max(1, len(depths) - 1)),
                      label=f'{d} layer' + ('s' if d > 1 else ''))
    ax_l.set_title(f'Widths at {ref_depth} hidden layers')
    ax_r.set_title(f'Depths at width {ref_width}')
    for ax in (ax_l, ax_r):
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.set_xlabel('t (log scale)')
        ax.grid(alpha=0.3, which='both')
        ax.legend(fontsize=8)
    ax_l.set_ylabel('relative score error  E||s_θ − s||² / E||s||²')
    fig.tight_layout()
    return _finish(fig, save_path, show)


def plot_capacity_samples(table, widths, depths, ref, means, max_points=1500, lim=3.0,
                          save_path=None, show=False):
    """ODE samples (seed 0, same x_T for all) per width x depth, plus the exact-score ODE samples."""
    nr, nc = len(depths), len(widths) + 1
    fig, axes = plt.subplots(nr, nc, figsize=(2.1 * nc, 2.1 * nr), squeeze=False)
    for i, d in enumerate(reversed(depths)):
        for j, w in enumerate(widths):
            ax = axes[i, j]
            if (w, d) in table:
                x = table[(w, d)]["runs"][0]["ode"]["x"][:max_points]
                ax.scatter(x[:, 0], x[:, 1], s=1, alpha=0.4, color='tab:purple')
                if table[(w, d)]["solved"]:
                    for s in ax.spines.values():
                        s.set_edgecolor('tab:green')
                        s.set_linewidth(2.5)
            if i == 0:
                ax.set_title(f'width {w}', fontsize=9)
            if j == 0:
                ax.set_ylabel(f'{d} layer' + ('s' if d > 1 else ''), fontsize=9)
        ax = axes[i, -1]
        if i == 0:
            x = ref["ode"]["x"][:max_points]
            ax.scatter(x[:, 0], x[:, 1], s=1, alpha=0.4, color='black')
            ax.set_title('exact score', fontsize=9)
        else:
            ax.axis('off')
    for ax in axes.flat:
        ax.scatter(means[:, 0], means[:, 1], marker='+', color='tab:red', s=25, lw=1)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_aspect('equal')
    fig.suptitle('Probability-flow ODE samples, same starting noise (green frame: solved)', fontsize=11)
    fig.tight_layout()
    return _finish(fig, save_path, show)
