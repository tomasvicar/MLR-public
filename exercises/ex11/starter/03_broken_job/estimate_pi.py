"""Estimate pi by throwing random points into a square (Monte Carlo).

A point (x, y) with x, y uniform in [0, 1) falls inside the quarter circle
x^2 + y^2 <= 1 with probability pi / 4, so pi ~ 4 * hits / samples.
The error shrinks like 1 / sqrt(samples): 100x more samples, one more digit.

Standard library only, so it runs with the plain `python3` of a compute node.

    python3 estimate_pi.py --samples 2000000 --out result.txt
"""
import argparse
import math
import random
import socket
import time

parser = argparse.ArgumentParser()
parser.add_argument("--samples", type=int, default=2_000_000)
# The default seed gives typical errors (about 1e-3 for 2 M samples), so the
# 1 / sqrt(samples) rule shows; some seeds are much luckier than usual.
parser.add_argument("--seed", type=int, default=8)
parser.add_argument("--out", default="result.txt")
args = parser.parse_args()

rng = random.Random(args.seed)
chunks = 10                                   # report progress ten times
per_chunk = args.samples // chunks
hits = 0
start = time.time()
print(f"{args.samples:,} samples on {socket.gethostname()}", flush=True)

for chunk in range(1, chunks + 1):
    for _ in range(per_chunk):
        x = rng.random()
        y = rng.random()
        if x * x + y * y <= 1.0:
            hits += 1
    elapsed = time.time() - start
    done = chunk * per_chunk
    print(f"{10 * chunk:3d} % done after {elapsed:6.1f} s  "
          f"({done / elapsed / 1e6:.2f} M samples/s)  pi ~ {4 * hits / done:.6f}", flush=True)

estimate = 4 * hits / done
result = (f"pi estimate  {estimate:.8f}\n"
          f"error        {abs(estimate - math.pi):.2e}\n"
          f"samples      {done:,}\n"
          f"run time     {time.time() - start:.1f} s\n"
          f"node         {socket.gethostname()}\n")
with open(args.out, "w") as f:
    f.write(result)
print(result, end="")
