"""Step 5: train one small model and write its results. Run by job.pbs.

The e-bike data of lab 6: will the battery run out on this trip? An RBF SVM
with fixed parameters (C=10, gamma=0.1), the same split, cleaning and pipeline
as in lab 10. It reports the 5-fold CV accuracy on the training trips and the
accuracy on the held-out test trips.

    python train.py ebikes.csv results/

Writes results/metrics.json (the numbers, the node and the PBS job) and
results/report.txt (a short text report with the confusion matrix).
On your laptop:  uv run --with-requirements requirements.txt python train.py ../data/ebikes.csv results/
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
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

NUMERIC = ["capacity_wh", "charge_pct", "battery_age_years", "distance_km",
           "ascent_m", "temperature_c", "headwind_kmh", "payload_kg"]
CATEGORICAL = ["surface", "bike_type", "assistance"]
C, GAMMA = 10.0, 0.1

data_path, out = sys.argv[1], sys.argv[2]
start = time.time()
ebikes = pd.read_csv(data_path)
X = ebikes[NUMERIC + CATEGORICAL].copy()
# Impossible readings become missing (a fixed rule, it learns nothing).
X.loc[~X["charge_pct"].between(0, 100), "charge_pct"] = np.nan
X.loc[X["distance_km"] <= 0, "distance_km"] = np.nan
X_train, X_test, y_train, y_test = train_test_split(
    X, ebikes["runs_out"], test_size=0.25, stratify=ebikes["runs_out"], random_state=42)

numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
categorical = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
model = Pipeline([("prep", ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])),
                  ("model", SVC(kernel="rbf", C=C, gamma=GAMMA))])

cv = cross_val_score(model, X_train, y_train, cv=StratifiedKFold(5, shuffle=True, random_state=0))
pred = model.fit(X_train, y_train).predict(X_test)
test_acc = float((pred == y_test).mean())

metrics = {"model": "RBF SVM", "C": C, "gamma": GAMMA,
           "cv_accuracy_mean": round(float(cv.mean()), 4), "cv_accuracy_std": round(float(cv.std()), 4),
           "test_accuracy": round(test_acc, 4), "n_train": len(y_train), "n_test": len(y_test),
           "node": socket.gethostname(), "pbs_job": os.environ.get("PBS_JOBID", "local"),
           "seconds": round(time.time() - start, 1)}
os.makedirs(out, exist_ok=True)
with open(os.path.join(out, "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
with open(os.path.join(out, "report.txt"), "w") as f:
    f.write(f"RBF SVM, C={C}, gamma={GAMMA}, trained on {len(y_train)} trips "
            f"on {metrics['node']} (PBS job {metrics['pbs_job']})\n\n")
    f.write(f"5-fold CV accuracy on the training trips: {cv.mean():.4f} +- {cv.std():.4f}\n")
    f.write(f"accuracy on the {len(y_test)} test trips: {test_acc:.4f}\n\n")
    f.write("confusion matrix of the test trips (rows: true 0/1, columns: predicted 0/1)\n")
    f.write(f"{confusion_matrix(y_test, pred)}\n\n")
    f.write(classification_report(y_test, pred, digits=3))
print(json.dumps(metrics, indent=2))
print(f"written {out}/metrics.json and {out}/report.txt")
