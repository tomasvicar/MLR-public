"""Flow matching on a 2-D toy: the five training lines and Euler sampling.

The data are a ring of six small Gaussian blobs (the same ring as on the
slides of the twelfth lecture). A small MLP learns the velocity
v_theta(x_t, t) ~ eps - x_0 on the straight path x_t = (1 - t) x_0 + t eps
(data at t = 0, noise at t = 1). Sampling starts from noise at t = 1 and
walks against the arrows, x <- x - dt * v, in N equal steps.

Things to try: fewer training iterations, N = 1 (every sample lands near the
mean of the data, the origin), N = 2, 4, 64; a different dataset in `ring()`.

    uv run python lectures/L12/code/flow_matching_2d.py      (about a minute on a CPU)
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

torch.manual_seed(0)
rng = np.random.default_rng(0)


def ring(n, k=6, radius=2.0, s=0.15):
    """n points from k Gaussian blobs on a circle."""
    angles = 2 * np.pi * rng.integers(0, k, n) / k
    centres = radius * np.stack([np.cos(angles), np.sin(angles)], 1)
    return torch.tensor(centres + s * rng.standard_normal((n, 2)), dtype=torch.float32)


class Velocity(nn.Module):
    """v_theta(x, t): the input is the point and the noise level."""

    def __init__(self, width=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(3, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, 2))

    def forward(self, x, t):
        return self.net(torch.cat([x, t], dim=1))


model = Velocity()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
losses = []
for it in range(4000):
    x0 = ring(256)
    # --- the five lines of the slide ---
    eps = torch.randn_like(x0)
    t = torch.rand(len(x0), 1)
    xt = (1 - t) * x0 + t * eps
    loss = ((model(xt, t) - (eps - x0)) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    losses.append(loss.item())
    if (it + 1) % 1000 == 0:
        print(f"iteration {it + 1}: loss {np.mean(losses[-200:]):.3f}")
# The loss does not go to zero: lines cross, so the best the network can do
# is the average arrow (slide "Lines cross: the network learns the average arrow").


@torch.no_grad()
def sample(n_steps, n=2000, seed=1):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 2, generator=g)
    ts = torch.linspace(1.0, 0.0, n_steps + 1)
    for a, b in zip(ts[:-1], ts[1:]):
        x = x - (a - b) * model(x, a.expand(n, 1))
    return x.numpy()


fig, axes = plt.subplots(1, 5, figsize=(14, 3))
for ax, n_steps in zip(axes[:4], (1, 2, 4, 64)):
    x = sample(n_steps)
    ax.scatter(x[:, 0], x[:, 1], s=1)
    ax.set_title(f"N = {n_steps} Euler steps")
    ax.set_xlim(-3, 3); ax.set_ylim(-3, 3); ax.set_aspect("equal")
one = sample(1)
print("N = 1: mean of the samples", one.mean(0).round(3), "spread", one.std(0).round(3))
axes[4].plot(np.convolve(losses, np.ones(100) / 100, mode="valid"))
axes[4].set_title("training loss (moving average)")
axes[4].set_xlabel("iteration")
plt.tight_layout()
plt.show()
