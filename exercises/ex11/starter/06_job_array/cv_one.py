"""Step 6: one sub-job of the array = one value of C. Run by job.pbs.

    python cv_one.py INDEX ebikes.csv results/

INDEX (1-8, from $PBS_ARRAY_INDEX) picks C from a log grid, 0.01 ... 30;
gamma stays fixed at 0.1. The score is the 5-fold CV accuracy on the training
trips, repeated 3 times with other shuffles (the same split, cleaning and
pipeline as in step 5). Writes results/<INDEX>.json; collect.py makes the table.
On your laptop:  uv run --with-requirements requirements.txt python cv_one.py 3 ../data/ebikes.csv results/
"""
import json
import os
import socket
import sys
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

NUMERIC = ["capacity_wh", "charge_pct", "battery_age_years", "distance_km",
           "ascent_m", "temperature_c", "headwind_kmh", "payload_kg"]
CATEGORICAL = ["surface", "bike_type", "assistance"]
C_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30]      # index 1 ... 8: half a decade apart
GAMMA = 0.1

index, data_path, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
if not 1 <= index <= len(C_GRID):
    sys.exit(f"index {index} is outside 1-{len(C_GRID)}: submit with qsub -J 1-{len(C_GRID)} job.pbs")
C = C_GRID[index - 1]
start = time.time()

ebikes = pd.read_csv(data_path)
X = ebikes[NUMERIC + CATEGORICAL].copy()
X.loc[~X["charge_pct"].between(0, 100), "charge_pct"] = np.nan
X.loc[X["distance_km"] <= 0, "distance_km"] = np.nan
# Only the training trips: the test trips are not used to choose C.
X_train, _, y_train, _ = train_test_split(
    X, ebikes["runs_out"], test_size=0.25, stratify=ebikes["runs_out"], random_state=42)

numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
categorical = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
model = Pipeline([("prep", ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])),
                  ("model", SVC(kernel="rbf", C=C, gamma=GAMMA))])
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)   # the same folds for every C
scores = cross_val_score(model, X_train, y_train, cv=cv)

result = {"index": index, "C": C, "gamma": GAMMA,
          "cv_accuracy_mean": round(float(scores.mean()), 4), "cv_accuracy_std": round(float(scores.std()), 4),
          "node": socket.gethostname(), "pbs_job": os.environ.get("PBS_JOBID", "local"),
          "seconds": round(time.time() - start, 1)}
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, f"{index}.json"), "w") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result))
