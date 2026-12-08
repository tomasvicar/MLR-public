"""Train a small class-conditional flow-matching model on BloodMNIST (run once).

The real-image example of the twelfth lecture: the five-line flow-matching
loop of the slide *The training target: a velocity*, a small U-Net (the tenth
lecture) with the noise level and the cell type as extra inputs, and the
blood cells of the seventh lab (official MedMNIST training split, 11 959
images of 28 x 28 x 3 pixels, 8 cell types).

The run takes minutes on a GPU and hours on a CPU, so it is **not** part of
`make_figures.py`. It is run once; the results are committed in
`lectures/L12/code/cache/` and the figure generator only loads and checks them.

    uv run python lectures/L12/code/train_bloodmnist_flow.py            # the real run (GPU if present)
    uv run python lectures/L12/code/train_bloodmnist_flow.py --smoke    # a few iterations on the CPU, output to a temp dir

Outputs (in `--out`, default `lectures/L12/code/cache/`):

* `bloodmnist_flow_ema.pt` — the EMA weights in float16 (the samples below are
  generated from exactly these weights, converted back to float32);
* `bloodmnist_samples.npz` — uint8 images (N, 28, 28, 3):
  `steps_<N>` for N in 1, 2, 4, 8, 64 (8 x 8 grid, row = cell type, same noise),
  `guidance_<w>` for w in 0, 1, 3, 7 (the same grid, 64 steps),
  `trajectory` (17, 64, 28, 28, 3) — the 64-step run at every fourth step,
  `noise` — the float32 starting noise, `labels` — the class of every sample;
* `bloodmnist_metrics.json` — losses, time, parameter count, nearest-neighbour
  distances to the training set, a classifier check of the guidance series;
* `README.md` — the command, versions, seeds, the run time and SHA-256 sums.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")   # deterministic cuBLAS

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CACHE = HERE / "cache"
URL = "https://zenodo.org/records/10519652/files/bloodmnist.npz?download=1"
MD5 = "7053d0359d879ad8a5505303e11de1dc"
DATA = REPO / "exercises" / "_datasety" / "ex07_agent" / "bloodmnist.npz"   # as lab 7
CLASSES = ("basophil", "eosinophil", "erythroblast", "immature granulocyte",
           "lymphocyte", "monocyte", "neutrophil", "platelet")
N_CLASSES = 8
NULL_CLASS = 8                    # the "no class" token for classifier-free guidance
STEP_SERIES = (1, 2, 4, 8, 64)
GUIDANCE_SERIES = (0, 1, 3, 7)
MAIN_STEPS = 64
MAIN_W = 1.0                      # the plain conditional model (no extra guidance)
SNAPSHOT_EVERY = 4                # 64 / 4 + 1 = 17 trajectory snapshots
SEED = 12


# ----------------------------------------------------------------------------- data
def load_bloodmnist(split: str = "train"):
    """Images scaled to [-1, 1] as (n, 3, 28, 28) float32 and labels (n,).

    Same file, URL and MD5 check as lab 7 (`exercises/ex07/agent_reference.py`);
    the scaling differs: a generator needs a fixed range, not standardisation.
    """
    if not DATA.exists():
        DATA.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading BloodMNIST to {DATA}")
        urllib.request.urlretrieve(URL, DATA)
    if hashlib.md5(DATA.read_bytes()).hexdigest() != MD5:
        raise SystemExit(f"MD5 mismatch for {DATA}")
    raw = np.load(DATA)
    x = raw[f"{split}_images"].astype(np.float32) / 127.5 - 1.0     # (n, 28, 28, 3)
    y = raw[f"{split}_labels"].ravel().astype(np.int64)
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2)), y


def to_uint8(x: torch.Tensor | np.ndarray) -> np.ndarray:
    """(n, 3, 28, 28) in [-1, 1] -> (n, 28, 28, 3) uint8."""
    if isinstance(x, torch.Tensor):
        x = x.detach().float().cpu().numpy()
    x = np.clip((x + 1.0) * 127.5, 0, 255)
    return np.round(x).astype(np.uint8).transpose(0, 2, 3, 1)


# ----------------------------------------------------------------------------- model
def time_embedding(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    """Sinusoidal encoding of the noise level (the eleventh lecture's formula,
    with the position replaced by 1000 t)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
    angles = 1000.0 * t[:, None] * freqs[None]
    return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)


class ResBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, emb: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb, c_out)
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        h = h + self.emb(e)[:, :, None, None]           # noise level + class, every block
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class FlowUNet(nn.Module):
    """28 -> 14 -> 7, channels 32 / 64 / 128, two residual blocks per level."""

    def __init__(self, ch=(32, 64, 128), emb: int = 128):
        super().__init__()
        c1, c2, c3 = ch
        self.temb = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.cemb = nn.Embedding(N_CLASSES + 1, emb)
        self.inp = nn.Conv2d(3, c1, 3, padding=1)
        self.d1 = nn.ModuleList([ResBlock(c1, c1, emb), ResBlock(c1, c1, emb)])
        self.down1 = nn.Conv2d(c1, c2, 3, stride=2, padding=1)       # 28 -> 14
        self.d2 = nn.ModuleList([ResBlock(c2, c2, emb), ResBlock(c2, c2, emb)])
        self.down2 = nn.Conv2d(c2, c3, 3, stride=2, padding=1)       # 14 -> 7
        self.mid = nn.ModuleList([ResBlock(c3, c3, emb), ResBlock(c3, c3, emb)])
        self.up2 = nn.ConvTranspose2d(c3, c2, 2, stride=2)            # 7 -> 14
        self.u2 = nn.ModuleList([ResBlock(2 * c2, c2, emb), ResBlock(c2, c2, emb)])
        self.up1 = nn.ConvTranspose2d(c2, c1, 2, stride=2)            # 14 -> 28
        self.u1 = nn.ModuleList([ResBlock(2 * c1, c1, emb), ResBlock(c1, c1, emb)])
        self.out_norm = nn.GroupNorm(8, c1)
        self.out = nn.Conv2d(c1, 3, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, y):
        e = self.temb(time_embedding(t)) + self.cemb(y)
        h = self.inp(x)
        for b in self.d1:
            h = b(h, e)
        s1 = h
        h = self.down1(h)
        for b in self.d2:
            h = b(h, e)
        s2 = h
        h = self.down2(h)
        for b in self.mid:
            h = b(h, e)
        h = self.up2(h)
        h = torch.cat([h, s2], 1)
        for b in self.u2:
            h = b(h, e)
        h = self.up1(h)
        h = torch.cat([h, s1], 1)
        for b in self.u1:
            h = b(h, e)
        return self.out(F.silu(self.out_norm(h)))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- sampling
@torch.no_grad()
def sample(model, noise: torch.Tensor, labels: torch.Tensor, n_steps: int,
           w: float = MAIN_W, snapshot_every: int | None = None):
    """Euler from t = 1 to t = 0: x <- x - dt v, v = v_null + w (v_c - v_null)."""
    model.eval()
    x = noise.clone()
    ts = torch.linspace(1.0, 0.0, n_steps + 1, device=noise.device)
    null = torch.full_like(labels, NULL_CLASS)
    snaps = [x.clone()] if snapshot_every else None
    for i in range(n_steps):
        tt = ts[i].expand(len(x))
        if w == 1:
            v = model(x, tt, labels)
        elif w == 0:
            v = model(x, tt, null)
        else:
            vu, vc = model(x, tt, null), model(x, tt, labels)
            v = vu + w * (vc - vu)
        x = x - (ts[i] - ts[i + 1]) * v
        if snapshot_every and (i + 1) % snapshot_every == 0:
            snaps.append(x.clone())
    return (x, snaps) if snapshot_every else x


def grid_noise_and_labels(seed: int = SEED, per_class: int = 8):
    """The fixed starting noise of every sample series (CPU generator)."""
    g = torch.Generator().manual_seed(seed + 1)
    labels = torch.arange(N_CLASSES).repeat_interleave(per_class)
    noise = torch.randn(len(labels), 3, 28, 28, generator=g)
    return noise, labels


def load_cached_model(path: Path, device: str = "cpu") -> FlowUNet:
    """The committed float16 EMA weights, converted to float32."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = FlowUNet()
    model.load_state_dict({k: v.float() for k, v in state.items()})
    return model.to(device).eval()


# ----------------------------------------------------------------------------- checks
class SmallCNN(nn.Module):
    """A quick cell-type classifier, used only to check the guided samples."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, N_CLASSES))

    def forward(self, x):
        return self.f(x)


def train_classifier(x, y, device, iters, batch=128, seed=SEED):
    torch.manual_seed(seed + 2)
    clf = SmallCNN().to(device)
    opt = torch.optim.Adam(clf.parameters(), 1e-3)
    g = torch.Generator().manual_seed(seed + 3)
    for _ in range(iters):
        idx = torch.randint(0, len(x), (batch,), generator=g)
        loss = F.cross_entropy(clf(x[idx].to(device)), y[idx].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return clf.eval()


@torch.no_grad()
def accuracy(clf, x, y, device):
    pred = torch.cat([clf(x[i:i + 512].to(device)).argmax(1).cpu()
                      for i in range(0, len(x), 512)])
    return float((pred == y).float().mean())


def nearest_train_distance(samples_u8: np.ndarray, train_u8: np.ndarray):
    """L2 distance (pixels in [-1, 1]) of every sample to its nearest training image."""
    a = samples_u8.reshape(len(samples_u8), -1).astype(np.float64) / 127.5 - 1
    b = train_u8.reshape(len(train_u8), -1).astype(np.float64) / 127.5 - 1
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    d2 = np.maximum(d2, 0)
    return np.sqrt(d2.min(1)), d2.argmin(1)


def train_train_nn_percentiles(train_u8: np.ndarray, n_probe=1000, seed=SEED):
    """Percentiles of the train-train nearest-neighbour distance (a probe of the set)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(train_u8), size=min(n_probe, len(train_u8)), replace=False)
    b = train_u8.reshape(len(train_u8), -1).astype(np.float64) / 127.5 - 1
    a = b[idx]
    d2 = (a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T
    d2[np.arange(len(idx)), idx] = np.inf
    nn_d = np.sqrt(np.maximum(d2.min(1), 0))
    return {f"p{p}": float(np.percentile(nn_d, p)) for p in (0, 1, 5, 50)} | {
        "share_exact_duplicates": float(np.mean(nn_d < 1e-9))}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- main
def pick_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--device", default="auto", help="auto | cuda | cuda:1 | mps | cpu")
    p.add_argument("--epochs", type=float, default=100.0)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--p-uncond", type=float, default=0.1, help="share of steps without the class")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--smoke", action="store_true",
                   help="a few iterations on a small batch, output to a temp dir (not results)")
    args = p.parse_args(argv)

    device = pick_device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False      # CPU must reproduce the samples
    torch.backends.cudnn.allow_tf32 = False

    if args.smoke:
        out = Path(tempfile.mkdtemp(prefix="l12_smoke_")) if args.out is None else args.out
        iters, batch, clf_iters, per_class = 5, 16, 3, 8
    else:
        out = CACHE if args.out is None else args.out
        batch, clf_iters, per_class = args.batch, 1500, 8
    out.mkdir(parents=True, exist_ok=True)

    x_np, y_np = load_bloodmnist("train")
    xte_np, yte_np = load_bloodmnist("test")
    assert x_np.shape == (11_959, 3, 28, 28) and set(np.unique(y_np)) == set(range(8))
    x_all, y_all = torch.from_numpy(x_np), torch.from_numpy(y_np)
    if not args.smoke:
        iters = int(round(args.epochs * len(x_all) / batch))
    print(f"device {device}, {iters} iterations of batch {batch}, output {out}")

    model = FlowUNet().to(device)
    ema = FlowUNet().to(device)
    ema.load_state_dict(model.state_dict())
    for q in ema.parameters():
        q.requires_grad_(False)
    print(f"parameters: {n_params(model):,}".replace(",", " "))
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    g = torch.Generator().manual_seed(SEED)

    losses = []
    t_start = time.time()
    model.train()
    for it in range(iters):
        idx = torch.randint(0, len(x_all), (batch,), generator=g)
        x0, y = x_all[idx], y_all[idx].clone()
        flip_h = torch.rand(batch, generator=g) < 0.5
        flip_v = torch.rand(batch, generator=g) < 0.5
        x0 = torch.where(flip_h[:, None, None, None], x0.flip(3), x0)
        x0 = torch.where(flip_v[:, None, None, None], x0.flip(2), x0)
        y[torch.rand(batch, generator=g) < args.p_uncond] = NULL_CLASS
        eps = torch.randn(x0.shape, generator=g)
        t = torch.rand(batch, generator=g)
        x0, y, eps, t = x0.to(device), y.to(device), eps.to(device), t.to(device)
        # --- the five lines of the slide ---
        xt = (1 - t[:, None, None, None]) * x0 + t[:, None, None, None] * eps
        loss = ((model(xt, t, y) - (eps - x0)) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(args.ema).add_(pm, alpha=1 - args.ema)
        losses.append(loss.item())
        if (it + 1) % 200 == 0 or it == iters - 1:
            el = time.time() - t_start
            print(f"  it {it + 1:>6}/{iters}  loss {np.mean(losses[-200:]):.4f}  "
                  f"{el / 60:.1f} min  ({el / (it + 1):.3f} s/it)")
    train_seconds = time.time() - t_start
    for be, bm in zip(ema.buffers(), model.buffers()):
        be.copy_(bm)

    # the committed weights are float16; sample from exactly those
    weights = out / "bloodmnist_flow_ema.pt"
    torch.save({k: v.half().cpu() for k, v in ema.state_dict().items()}, weights)
    gen = load_cached_model(weights, device)

    noise, labels = grid_noise_and_labels(per_class=per_class)
    noise_d, labels_d = noise.to(device), labels.to(device)
    arrays = {"noise": noise.numpy(), "labels": labels.numpy()}
    for n_steps in STEP_SERIES:
        arrays[f"steps_{n_steps}"] = to_uint8(sample(gen, noise_d, labels_d, n_steps))
    for w in GUIDANCE_SERIES:
        arrays[f"guidance_{w}"] = to_uint8(sample(gen, noise_d, labels_d, MAIN_STEPS, w))
    final, snaps = sample(gen, noise_d, labels_d, MAIN_STEPS, MAIN_W,
                          snapshot_every=SNAPSHOT_EVERY)
    arrays["trajectory"] = np.stack([to_uint8(s) for s in snaps])
    assert arrays["trajectory"].shape[0] == MAIN_STEPS // SNAPSHOT_EVERY + 1
    assert np.array_equal(arrays["trajectory"][-1], arrays[f"steps_{MAIN_STEPS}"])
    samples_path = out / "bloodmnist_samples.npz"
    np.savez_compressed(samples_path, **arrays)

    # quality checks (recorded; the thresholds are set after the first run)
    train_u8 = to_uint8(x_all)
    nn_d, nn_i = nearest_train_distance(arrays[f"steps_{MAIN_STEPS}"], train_u8)
    tt_nn = train_train_nn_percentiles(train_u8)
    clf = train_classifier(x_all, y_all, device, clf_iters)
    clf_test = accuracy(clf, torch.from_numpy(xte_np), torch.from_numpy(yte_np), device)
    cond_acc = {}
    for w in GUIDANCE_SERIES:
        s = torch.from_numpy(arrays[f"guidance_{w}"].transpose(0, 3, 1, 2).astype(np.float32)
                             / 127.5 - 1)
        cond_acc[str(w)] = accuracy(clf, s, labels, device)
    one_step = arrays["steps_1"].astype(np.float64) / 127.5 - 1
    class_means = np.stack([x_np[y_np == c].mean(0).transpose(1, 2, 0) for c in range(8)])
    dist_mean = float(np.abs(one_step - class_means[labels.numpy()]).max())

    metrics = {
        "device": device, "torch": torch.__version__, "python": platform.python_version(),
        "smoke": args.smoke, "parameters": n_params(model), "iterations": iters,
        "batch": batch, "epochs": iters * batch / len(x_all), "lr": args.lr, "ema": args.ema,
        "p_uncond": args.p_uncond, "seed": SEED, "train_seconds": round(train_seconds, 1),
        "loss_first_200": float(np.mean(losses[:200])), "loss_last_200": float(np.mean(losses[-200:])),
        "loss_curve_every_100": [float(np.mean(losses[i:i + 100])) for i in range(0, len(losses), 100)],
        "main_steps": MAIN_STEPS, "main_w": MAIN_W,
        "nn_distance_samples": {"min": float(nn_d.min()), "median": float(np.median(nn_d)),
                                "nearest_index": nn_i.tolist()},
        "nn_distance_train_train": tt_nn,
        "classifier_test_accuracy": clf_test,
        "conditional_accuracy_by_w": cond_acc,
        "one_step_max_abs_to_class_mean": dist_mean,
    }
    (out / "bloodmnist_metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")

    cmd = "uv run python lectures/L12/code/train_bloodmnist_flow.py" + (
        f" --device {args.device}" if args.device != "auto" else "")
    readme = f"""# Cached BloodMNIST flow-matching model (lecture 12)

Produced by `{cmd}` — do not edit by hand; rerun the script instead.
`make_figures.py` only loads these files and checks them.

- smoke run: {args.smoke}
- device: {device}; torch {torch.__version__}; Python {platform.python_version()}; {platform.platform()}
- seed {SEED}; {iters} iterations of batch {batch} ({metrics['epochs']:.1f} epochs); AdamW lr {args.lr}; EMA {args.ema}; class dropped with p = {args.p_uncond}
- parameters: {n_params(model)}
- training time: {train_seconds / 60:.1f} min
- loss (mean of the last 200 iterations): {metrics['loss_last_200']:.4f}
- classifier test accuracy {clf_test:.3f}; share of samples classified as the requested type by guidance w: {cond_acc}

| file | SHA-256 |
|---|---|
| `bloodmnist_flow_ema.pt` | `{sha256(weights)}` |
| `bloodmnist_samples.npz` | `{sha256(samples_path)}` |
"""
    (out / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps({k: v for k, v in metrics.items() if k != "loss_curve_every_100"}, indent=1))
    print(f"\nwritten to {out}")
    if args.smoke:
        print("smoke run: these files are NOT results; delete the directory.")
    print("\nThe real run (one command, on a GPU machine):\n"
          "    uv run python lectures/L12/code/train_bloodmnist_flow.py\n"
          "then commit lectures/L12/code/cache/ and run make_figures.py.")


if __name__ == "__main__":
    main()
