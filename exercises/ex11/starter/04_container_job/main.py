"""Train a very small neural network on the e-bike data of lab 6 (a few seconds).

Does the battery run out on the trip (runs_out = 1)? A two-layer MLP on the
numeric columns. Runs on the GPU when the job has one, otherwise on the CPU.

    python main.py --data ebikes.csv --out results --index 0

--index picks the hidden-layer size from HIDDEN.
"""
import argparse
import csv
import json
import os
import socket
import time

import numpy as np
import torch
from tabulate import tabulate          # the extra package installed by pip in the job

HIDDEN = [4, 16, 64, 256]              # --index 0, 1, 2, 3
NUMERIC = ["capacity_wh", "charge_pct", "battery_age_years", "distance_km",
           "ascent_m", "temperature_c", "headwind_kmh", "payload_kg"]

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="ebikes.csv")
parser.add_argument("--out", default="results")
parser.add_argument("--index", type=int, default=0)
parser.add_argument("--epochs", type=int, default=300)
args = parser.parse_args()
hidden = HIDDEN[args.index]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"node {socket.gethostname()} | torch {torch.__version__} | device {device}"
      + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""), flush=True)

# --- data: numeric columns, missing values -> column median, standardised ----
with open(args.data) as f:
    rows = list(csv.DictReader(f))
X = np.array([[float(r[c]) if r[c] else np.nan for c in NUMERIC] for r in rows], dtype=np.float32)
y = np.array([float(r["runs_out"]) for r in rows], dtype=np.float32)
rng = np.random.default_rng(0)
order = rng.permutation(len(y))
train, val = order[: int(0.75 * len(y))], order[int(0.75 * len(y)):]
median = np.nanmedian(X[train], axis=0)
X = np.where(np.isnan(X), median, X)
X = (X - X[train].mean(axis=0)) / X[train].std(axis=0)
X_train, y_train = torch.tensor(X[train], device=device), torch.tensor(y[train], device=device)
X_val, y_val = torch.tensor(X[val], device=device), torch.tensor(y[val], device=device)

# --- model and training (full batch) -----------------------------------------
torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(len(NUMERIC), hidden), torch.nn.ReLU(),
                            torch.nn.Linear(hidden, 1)).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
loss_fn = torch.nn.BCEWithLogitsLoss()

log = []
start = time.time()
for epoch in range(1, args.epochs + 1):
    optimizer.zero_grad()
    loss = loss_fn(model(X_train).squeeze(1), y_train)
    loss.backward()
    optimizer.step()
    if epoch % 50 == 0:
        with torch.no_grad():
            val_acc = ((model(X_val).squeeze(1) > 0) == (y_val > 0.5)).float().mean().item()
        log.append([epoch, round(loss.item(), 4), round(val_acc, 4)])
seconds = time.time() - start
print(tabulate(log, headers=["epoch", "train loss", "val accuracy"]), flush=True)

# --- save the results --------------------------------------------------------
os.makedirs(args.out, exist_ok=True)
result = {"index": args.index, "hidden": hidden, "val_accuracy": log[-1][2],
          "train_seconds": round(seconds, 2), "device": str(device),
          "node": socket.gethostname(), "pbs_job": os.environ.get("PBS_JOBID", "local")}
with open(os.path.join(args.out, f"metrics_{args.index}.json"), "w") as f:
    json.dump(result, f, indent=2)
torch.save(model.state_dict(), os.path.join(args.out, f"model_{args.index}.pt"))
print(json.dumps(result))
