"""
schedule_layers.py -- the noise schedule next to the three hidden layers, per schedule.

One row per noise schedule, in the order they finish denoising (late, linear,
constant; the 30k-step seed-0 networks from schedule_study.py). Columns:

    1. the schedule: sigma_t against t (this row's schedule in black, the other two
       faint), with a green circle at the current time
    2-4. layers 1-3: each unit's mean activation over the reverse-SDE particles at
       each time, one row per unit, filling in left to right as sampling runs.
       Each unit is scaled to its own maximum; units are sorted by the time at which
       they are most active, and units that never fire (dead) are at the bottom.
    5. the particles being denoised at the current time, coloured by the blob they
       end in.

Every panel's x-axis is t, running from T (left) to t_min (right), the direction
sampling runs, so the rasters fill in as the green circle moves. All schedules
start from the same x_T and use the same noise draws.

Outputs in plots/layers/schedule_slide/:
    schedule_layers.mp4           the animation for slides (sharp, small)
    schedule_layers.gif           the same, 1280 px wide (plays once, then holds the last frame)
    schedule_layers_t=<t>.png     stills at a few times
    schedule_layers_final.png     the last frame (everything filled in)

    python schedule_layers.py
"""

import os
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FFMpegWriter, FuncAnimation

from activation_animation import load_schedule_model
from diffusion_policy import eps_to_score, reverse_sde_sample
from distributions import sigma
from helper_plotting import ANGLE_COLOR
from layer_analysis import capture

OUT = os.path.join("plots", "layers", "schedule_slide")
STILL_TIMES = (0.6, 0.3, 0.1)       # plus the final frame (t_min)
N_PARTICLES = 1200
N_COLUMNS = 150                     # raster time columns = animation frames
GREEN = "#2ca02c"
ROW_ORDER = ("late", "linear", "constant")    # by when the blobs form: earliest first
GIF_WIDTH = 1280                    # px
LIM = 3.5                           # half-width of the particle panel


@torch.no_grad()
def collect(kind, seed=0):
    """Per-unit mean activation over the particles at N_COLUMNS times, for one schedule."""
    model, sched, t_min = load_schedule_model(kind)
    score_fn = lambda x, t: eps_to_score(model(x, t), t, **sched)
    gen = torch.Generator().manual_seed(seed)
    _, times, path = reverse_sde_sample(score_fn, N_PARTICLES, generator=gen, return_path=True,
                                        t_min=t_min, **sched)
    targets = torch.linspace(sched["t_max"], t_min, N_COLUMNS)
    idx = [int((times - t).abs().argmin()) for t in targets]
    col_t = times[idx]
    means = None
    for k, i in enumerate(idx):
        _, acts = capture(model, path[i], torch.full((N_PARTICLES, 1), float(times[i])))
        if means is None:
            means = [torch.zeros(a.shape[1], N_COLUMNS) for a in acts]
        for l, a in enumerate(acts):
            means[l][:, k] = a.mean(0)
    rasters = []
    for M in means:                     # sort by when each unit peaks; dead units last
        peak = M.max(1).values
        key = M.argmax(1).float()
        key[peak <= 1e-8] = N_COLUMNS + 1
        M = M[key.argsort()]
        rasters.append(M / M.max(1, keepdim=True).values.clamp_min(1e-8))
    t_curve = torch.linspace(t_min, sched["t_max"], 400)
    end = path[-1]
    return {"kind": kind, "sched": sched, "t_min": t_min, "col_t": col_t, "rasters": rasters,
            "particles": path[idx], "end_angle": torch.atan2(end[:, 1], end[:, 0]),
            "dead": [int((M.max(1).values <= 1e-8).sum()) for M in means],
            "t_curve": t_curve, "sigma_curve": sigma(t_curve, **sched)}


def build_figure(data):
    """Figure with one row per schedule; returns (fig, update(k)) for column k."""
    plt.rcParams["font.family"] = ["Cabin", "DejaVu Sans"]
    n_rows, n_layers = len(data), len(data[0]["rasters"])
    fig, axes = plt.subplots(n_rows, 2 + n_layers, figsize=(16.5, 2.75 * n_rows + 1.0),
                             layout="constrained",
                             gridspec_kw={"width_ratios": [1.2] + [1] * n_layers + [0.85]})
    t_hi, t_lo = data[0]["sched"]["t_max"], data[0]["t_min"]
    markers, images, dots = [], [], []
    for r, d in enumerate(data):
        ax = axes[r, 0]
        for other in data:
            if other is not d:
                ax.plot(other["t_curve"], other["sigma_curve"], color="0.8", lw=1.2)
        ax.plot(d["t_curve"], d["sigma_curve"], color="black", lw=2)
        markers.append(ax.scatter([t_hi], [1.0], s=90, facecolor=GREEN, edgecolor="white",
                                  lw=1.2, zorder=3, clip_on=False))
        ax.set_xlim(t_hi, 0)                 # sampling direction: left to right
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("noise level σₜ")
        ax.set_title(f"{d['kind']} schedule", fontweight="bold", loc="left")
        ax.grid(alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
        if r == n_rows - 1:
            ax.set_xlabel("time t  (sampling runs left → right)")
        row = []
        for l, M in enumerate(d["rasters"]):
            ax = axes[r, 1 + l]
            shown = torch.full_like(M, float("nan"))
            im = ax.imshow(shown.numpy(), aspect="auto", cmap="magma", vmin=0, vmax=1,
                           interpolation="nearest", extent=[t_hi, t_lo, M.shape[0], 0])
            ax.set_facecolor("white")
            row.append(im)
            ax.set_xlim(t_hi, 0)
            ax.set_yticks([0, M.shape[0] // 2, M.shape[0]])
            if l == 0:
                ax.set_ylabel("unit (sorted by peak time)")
            ax.text(0.98, 0.04, f"{d['dead'][l]} dead", transform=ax.transAxes, ha="right",
                    va="bottom", color="white", fontsize=9,
                    bbox={"facecolor": "black", "edgecolor": "none", "alpha": 0.7, "pad": 2})
            if r == 0:
                ax.set_title(f"layer {l + 1}", fontweight="bold")
            if r == n_rows - 1:
                ax.set_xlabel("time t")
        images.append(row)
        ax = axes[r, -1]                     # the distribution being denoised
        p = d["particles"][0]
        dots.append(ax.scatter(p[:, 0], p[:, 1], s=1.5, alpha=0.6, lw=0, c=d["end_angle"],
                               **ANGLE_COLOR))
        ax.set_xlim(-LIM, LIM)
        ax.set_ylim(-LIM, LIM)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        if r == 0:
            ax.set_title("particles", fontweight="bold")
        if r == n_rows - 1:
            ax.set_xlabel("colour = blob it ends in")
    fig.colorbar(images[0][0], ax=axes[-1, 1:1 + n_layers].tolist(), location="bottom",
                 shrink=0.6, aspect=40,
                 label="mean activation over particles (each unit scaled to its own max)")
    sup = fig.suptitle("", fontsize=13)

    def update(k):
        for r, d in enumerate(data):
            t = float(d["col_t"][k])
            markers[r].set_offsets([[t, float(sigma(torch.tensor(t), **d["sched"]))]])
            for l, M in enumerate(d["rasters"]):
                shown = torch.full_like(M, float("nan"))
                shown[:, :k + 1] = M[:, :k + 1]
                images[r][l].set_data(shown.numpy())
            dots[r].set_offsets(d["particles"][k].numpy())
        sup.set_text(f"Mean activation of each unit while sampling,  t = {float(data[0]['col_t'][k]):.3f}")
        return []

    update(0)
    return fig, update


def main():
    os.makedirs(OUT, exist_ok=True)
    data = [collect(kind) for kind in ROW_ORDER]
    fig, update = build_figure(data)

    col_t = data[0]["col_t"]
    stills = [(f"t={t:g}", int((col_t - t).abs().argmin())) for t in STILL_TIMES]
    stills.append(("final", N_COLUMNS - 1))
    for name, k in stills:
        update(k)
        path = os.path.join(OUT, f"schedule_layers_{name}.png")
        fig.savefig(path, dpi=200)
        print(f"wrote {path}")

    anim = FuncAnimation(fig, update, frames=N_COLUMNS)
    # MP4 for slides: sharp, small, and PowerPoint plays it once by default.
    path = os.path.join(OUT, "schedule_layers.mp4")
    anim.save(path, writer=FFMpegWriter(fps=12, codec="libx264",
                                        extra_args=["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white",   # h264: even size
                                                    "-pix_fmt", "yuv420p", "-crf", "20"]), dpi=150)
    print(f"wrote {path}")
    plt.close(fig)
    gif = os.path.join(OUT, "schedule_layers.gif")
    mp4_to_gif(path, gif, width=GIF_WIDTH)
    print(f"wrote {gif}")


def mp4_to_gif(mp4, gif, width):
    """
    GIF from the MP4 with ffmpeg: one palette built from all frames (matplotlib's GIF
    writer picks a palette per frame, which turned the green marker gray), only the
    changed region stored per frame, and -loop -1 = play once, then hold the last frame.
    Kept small because viewers decode every frame into memory; at full size some
    stopped partway through.
    """
    graph = (f"scale={width}:-1:flags=lanczos,split[a][b];"
             "[a]palettegen=stats_mode=full[p];[b][p]paletteuse=dither=sierra2_4a:diff_mode=rectangle")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", mp4, "-vf", graph, "-loop", "-1", gif],
                   check=True)


if __name__ == "__main__":
    main()
