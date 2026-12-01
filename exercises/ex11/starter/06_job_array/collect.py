"""Step 6: one table out of the results of the array.

    python3 collect.py              (reads results/*.json, expects indexes 1-8)
    python3 collect.py 1 8          (another range of indexes)

Prints the values of C sorted by the CV accuracy, best first, names the
indexes whose result is still missing, and writes results/summary.csv.
Standard library only: runs with the plain python3 of a frontend (it only
reads small files), or on your laptop after downloading results/.
"""
import csv
import glob
import json
import os
import sys

first, last = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (1, 8)
rows = []
for path in glob.glob(os.path.join("results", "*.json")):
    with open(path) as f:
        rows.append(json.load(f))
rows.sort(key=lambda r: r["cv_accuracy_mean"], reverse=True)
missing = sorted(set(range(first, last + 1)) - {r["index"] for r in rows})

print(f"{len(rows)} of {last - first + 1} results" + (f", missing indexes: {missing}" if missing else ", complete"))
if not rows:
    sys.exit("nothing to collect yet: are the sub-jobs still queued or running? (qstat -u $USER)")
print(f"{'index':>5}  {'C':>8}  {'CV accuracy':>11}  {'std':>6}  node")
for r in rows:
    print(f"{r['index']:>5}  {r['C']:>8g}  {r['cv_accuracy_mean']:>11.4f}  {r['cv_accuracy_std']:>6.4f}  {r['node']}")

fields = ["index", "C", "gamma", "cv_accuracy_mean", "cv_accuracy_std", "node", "pbs_job", "seconds"]
with open(os.path.join("results", "summary.csv"), "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
best = rows[0]
print(f"best: C = {best['C']:g} (index {best['index']}), CV accuracy {best['cv_accuracy_mean']:.4f}"
      + ("" if not missing else "  - not final, results are missing"))
print("written results/summary.csv")
