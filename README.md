# Score-Based Diffusion on an 8-Gaussian Mixture

We use a VP-SDE diffusion model (Song et al., 2021), trained by noise prediction, and compare its learned score with the exact score of a 2D mixture of eight Gaussians.

This README covers the first half of the project, the **forward (noising) process**. It lives in `distributions.py` and does two things:

1. **`create_distribution`** creates the clean data: points scattered around 8 blobs on a circle.
2. **`perform_forward_pass`** adds noise to those points until they become plain random noise.

The output of step 2 is where the reverse (sampling) half of the project starts.

## Setup

Run these once in a terminal from the project folder:

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Point VS Code at the virtual environment

So VS Code uses the packages you just installed (for running, debugging and import checking):

1. Open the Command Palette: `Ctrl+Shift+P` (`Cmd+Shift+P` on macOS).
2. Run **Python: Select Interpreter**.
3. Pick the entry for `./.venv/bin/python` (labelled `.venv`). If it isn't listed, choose **Enter interpreter path...** and type `.venv/bin/python` (`.venv\Scripts\python.exe` on Windows).

The selected interpreter appears in the bottom-right of the status bar. New VS Code terminals will then activate `.venv` automatically.

## Quick start

To make the data, run the checks and save all the plots:

```
python distributions.py
```

To use the two functions in your own script:

```python
from distributions import create_distribution, perform_forward_pass

# 1. Clean data: 100,000 points around 8 blobs on a circle
weights, means, covs, x0 = create_distribution(
    n_samples=100000,
    n_components=8,
    radius=2.0,
    component_std=0.2,
)

# 2. Noise them all the way to the end time t_max
xT, eps = perform_forward_pass(
    x0,
    beta_min=0.1,
    beta_max=20.0,
    t_max=1.0,
)
```

Each setting must be written out by name, for example `radius=2.0` rather than just `2.0`. This stops two numbers being swapped by accident. The values above are the project defaults, also listed at the bottom of `distributions.py`.

## `create_distribution`: the clean data

It builds the target distribution: 8 round Gaussian blobs, evenly spaced on a circle. Then it draws sample points from it.

| Setting | Meaning | Default |
|---|---|---|
| `n_samples` | How many points to draw | `100000` |
| `n_components` | How many blobs | `8` |
| `radius` | Radius of the circle the blob centres sit on | `2.0` |
| `component_std` | Spread of each blob (larger means wider blobs) | `0.2` |
| `check` | Optional. `True` checks the points are centred and evenly spread, and stops with an error if not. Needs about 100,000 points to be reliable. | `False` |

**Returns** `weights, means, covs, x0`:
- `weights`: how likely each blob is (all equal: 1/8).
- `means`: the centre of each blob.
- `covs`: the shape and spread of each blob.
- `x0`: the clean points. This is the one you will usually use.

## `perform_forward_pass`: adding noise

It takes the clean points `x0` and blurs them with random noise up to a chosen time. At time 0 nothing has changed. By the end time `t_max`, the blob structure is gone and the points look like a standard bell-curve (Gaussian) cloud centred on zero. The reverse sampler starts from that cloud.

| Setting | Meaning | Default |
|---|---|---|
| `x0` | The clean points from `create_distribution` | none |
| `beta_min` | Noise rate at the start | `0.1` |
| `beta_max` | Noise rate at the end. Larger values erase the blobs sooner. | `20.0` |
| `t_max` | End time of the noising process | `1.0` |
| `t` | Optional. Stop at an earlier time instead of `t_max` | `t_max` |
| `check` | Optional. Checks the noised points are centred and evenly spread | `False` |
| `plot` | Optional. `True` opens the five plots below | `False` |
| `save_dir` | Optional. A folder to save the five plots in, e.g. `"plots"` | none |

**Returns** `xt, eps`:
- `xt`: the noisy points at time `t`.
- `eps`: the exact random noise that was added. The neural network learns to predict this.

## The plots

`python distributions.py` saves these to `plots/`, in this order. They all show the same noising process from different angles.

### 1. Animation of the forward process
![Forward process animation](plots/1_forward_animation.gif)

The whole cloud of points from start to finish. Each point is coloured by the blob it started in. The blobs spread out, blend together, and settle into one round cloud. The dashed circles show where a standard Gaussian should sit: they contain about 39% and 86% of its points.

### 2. Snapshots at five times
![Forward snapshots](plots/2_forward_snapshots.png)

Still frames at t = 0, 0.1, 0.2, 0.4 and 1.0. The blobs are clear at first and mostly gone by t = 0.4. At t = 1.0 the colours are fully mixed, so you can no longer tell where any point came from.

### 3. The noise schedule
![Noise schedule](plots/3_noise_schedule.png)

These curves set how fast the noise is added.
- **Left:** the noise rate rises steadily over time, and its running total grows faster and faster.
- **Middle:** the blue curve is how much of the original point is left; the orange curve is how much noise has been added. They cross at about t = 0.26, after which noise outweighs signal.
- **Right:** a check that should be a flat line at 1. It confirms the overall spread of the points stays the same size throughout.

### 4. Density over time
![Density over time](plots/4_density_over_time.png)

Each vertical slice is a histogram of the points' left–right position at one moment. Brighter means more points. On the left (t = 0) there are separate bright bands, one per blob position. They merge into a single band by about t = 0.3.

### 5. Individual paths
![Forward SDE paths](plots/5_forward_sde_paths.png)

A dozen single points followed through the whole process.
- **Left:** each path in 2D, from its start (dot) to its end (cross).
- **Right:** each point's left–right position over time.

Points start at their blob's position, wander randomly, and drift toward the centre as time goes on.
