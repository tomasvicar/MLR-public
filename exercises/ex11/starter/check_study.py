"""Check a shared Optuna study against the hand-in criteria. It reads, it never writes.

    python3 check_study.py handin/study/journal.log
    python3 check_study.py pilot/journal.log --min-jobs 1        (a pilot run)

Reads an Optuna journal file (JournalStorage + JournalFileBackend) and prints
the trials by state, the best value and its parameters, when the last trial
finished, and the PBS jobs and machines that finished at least one trial. It
relies on the convention of the hand-in: every trial sets the user attributes
`node` (socket.gethostname()) and `pbs_job` (the job's $PBS_JOBID).

Standard library only: it parses the journal file itself instead of importing
Optuna, so it runs with the plain python3 of a frontend (use it to watch a
running study, once a minute at most), or on your laptop after downloading the
journal. It checks; it does not run or tune anything.
"""
import argparse
import json
import os
import sys
from collections import Counter
from datetime import datetime, timezone

STATES = {0: "RUNNING", 1: "COMPLETE", 2: "PRUNED", 3: "FAIL", 4: "WAITING"}


def _param_value(internal, distribution_json):
    """Optuna stores a parameter in its internal form; turn it back into the real value."""
    dist = json.loads(distribution_json)
    if dist["name"] == "CategoricalDistribution":
        return dist["attributes"]["choices"][int(internal)]
    if dist["name"] == "IntDistribution":
        return int(internal)
    return internal


def read_study(path, name=None):
    """Replay the journal; return one study (by name, else the largest) as a dict with its trials.

    Each trial: number, state, value, params, user_attrs, start, complete.
    """
    if not os.path.exists(path):
        sys.exit(f"no journal at {path} yet: no worker has written to it (check qstat -u $USER)")
    studies, trials = [], []           # trials are numbered globally in the journal
    with open(path) as f:
        for line in f:
            try:
                op = json.loads(line)
            except json.JSONDecodeError:       # a line still being written
                continue
            code = op["op_code"]
            if code == 0:                                          # create study
                if op["study_name"] not in [s["name"] for s in studies]:
                    studies.append({"name": op["study_name"], "maximize": op["directions"] == [2],
                                    "user_attrs": {}, "trials": []})
            elif code == 2:                                        # study user attribute
                studies[op["study_id"]]["user_attrs"].update(op["user_attr"])
            elif code == 4:                                        # create trial
                study = studies[op["study_id"]]
                trial = {"number": len(study["trials"]), "state": STATES[op.get("state", 0)],
                         "value": (op.get("values") or [None])[0], "params": {},
                         "user_attrs": dict(op.get("user_attrs", {})),
                         "start": op.get("datetime_start"), "complete": op.get("datetime_complete")}
                trials.append(trial)
                study["trials"].append(trial)
            elif code in (5, 6, 8) and op["trial_id"] < len(trials):
                trial = trials[op["trial_id"]]
                if trial["state"] not in ("RUNNING", "WAITING"):
                    continue                                       # finished trials do not change
                if code == 5:                                      # parameter
                    trial["params"][op["param_name"]] = _param_value(op["param_value_internal"],
                                                                     op["distribution"])
                elif code == 6:                                    # state and value
                    trial["state"] = STATES[op["state"]]
                    trial["value"] = (op.get("values") or [None])[0]
                    trial["complete"] = op.get("datetime_complete", trial["complete"])
                else:                                              # trial user attribute
                    trial["user_attrs"].update(op["user_attr"])
    if not studies:
        sys.exit(f"no study in {path} yet")
    if name is not None:
        chosen = [s for s in studies if s["name"] == name]
        if not chosen:
            sys.exit(f"no study '{name}' in {path}; there are {[s['name'] for s in studies]}")
        return chosen[0]
    if len(studies) > 1:
        print(f"studies in the journal: {[s['name'] for s in studies]}; checking the largest")
    return max(studies, key=lambda s: len(s["trials"]))


def best_trial(study):
    done = [t for t in study["trials"] if t["state"] == "COMPLETE" and t["value"] is not None]
    if not done:
        return None
    return (max if study["maximize"] else min)(done, key=lambda t: t["value"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check a shared Optuna study (journal file).")
    parser.add_argument("journal", help="the journal file, e.g. study/journal.log")
    parser.add_argument("--study", help="study name (default: the largest study in the journal)")
    parser.add_argument("--min-jobs", type=int, default=16, help="PBS jobs with a complete trial required")
    args = parser.parse_args()

    study = read_study(args.journal, args.study)
    trials = study["trials"]
    states = Counter(t["state"] for t in trials)
    print(f"study '{study['name']}' ({args.journal}), "
          f"{'maximize' if study['maximize'] else 'minimize'}")
    print(f"trials: {len(trials)}  |  " + ", ".join(f"{n} {s.lower()}" for s, n in states.most_common()))
    best = best_trial(study)
    if best:
        params = ", ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in best["params"].items())
        print(f"best:   {best['value']:.4f}  (trial {best['number']}: {params})")
    finished = [t["complete"] for t in trials if t["complete"]]
    if finished:
        last = datetime.fromisoformat(max(finished))
        if last.tzinfo is None:
            last = last.astimezone()               # Optuna writes local time without a zone
        print(f"last trial finished {(datetime.now(timezone.utc) - last).total_seconds():.0f} s ago")

    missing = [t["number"] for t in trials if not {"node", "pbs_job"} <= set(t["user_attrs"])]
    if missing:
        print(f"WARNING: {len(missing)} trials lack the user attribute node or pbs_job "
              f"(e.g. trial {missing[0]}); they cannot count")
    # Only finished trials count: a job whose trials all failed did not contribute,
    # and trials run outside PBS (pbs_job "local") do not count either.
    complete = [t for t in trials if t["state"] == "COMPLETE"
                and t["user_attrs"].get("pbs_job") not in (None, "local") and "node" in t["user_attrs"]]
    nodes = Counter(t["user_attrs"]["node"] for t in complete)
    jobs = Counter(t["user_attrs"]["pbs_job"] for t in complete)
    print(f"with a complete trial: {len(jobs)} PBS jobs on {len(nodes)} machines")
    for node, n in sorted(nodes.items()):
        print(f"  {node:40s} {n:4d} complete trials")
    if states.get("RUNNING"):
        print(f"{states['RUNNING']} RUNNING - if qstat -u $USER shows no worker any more, "
              "those workers were killed and these trials never finish")
    verdict = "OK" if len(jobs) >= args.min_jobs else "NOT YET"
    print(f"criterion: at least {args.min_jobs} PBS jobs with a complete trial -> {verdict} ({len(jobs)})")
