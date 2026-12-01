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
