# Lab 11 starter: jobs on MetaCentrum

Example jobs to run **unchanged first**, then modify. The step-by-step
instructions are on the
[lab 11 page](https://tomasvicar.github.io/MLR-public/exercises/ex11.html) of
the course MPA-MLR; this is only the map.

**Your hand-in is a private copy of this repository:** *Use this template* →
*Create a new repository*, owner your own account, a name that makes clear it
is your lab 11 hand-in (e.g. `mlr-ex11`), visibility *Private*; invite
`MLRteacher` as a collaborator; clone that copy on your laptop. On MetaCentrum
clone this public starter (no GitHub login needed there):

```bash
# on a MetaCentrum frontend
git clone https://github.com/tomasvicar/MLR-metacentrum-starter.git
cd MLR-metacentrum-starter
```

| Folder | What it is |
| --- | --- |
| `01_cpu_job/` | A small CPU job: estimate pi on one core, with the full scratch pattern (copy in, compute, copy back, clean up). |
| `02_interactive/` | A cheat sheet for a few minutes in an interactive job (`qsub -I`). |
| `03_broken_job/` | A job that does not work. Find out why from the job's records and fix it. |
| `04_container_job/` | A small PyTorch training in NVIDIA's container, with an extra `pip` package. CPU by default; swapping two lines switches it to a GPU. |
| `05_agent_job/` | Step 5, run by your AI agent: one small scikit-learn job (an SVM on the e-bike data) with a Python environment built by `uv` in the scratch; it copies `results/metrics.json` and `results/report.txt` back. |
| `06_job_array/` | Step 6: a job array, `qsub -J 1-8 job.pbs`; each sub-job scores one value of the SVM's `C` (`$PBS_ARRAY_INDEX`), and `collect.py` (plain `python3`) makes the table `results/summary.csv`. |
| `check_study.py` | For the hand-in: checks a shared Optuna study (its journal file) against the criteria: trials, best value, PBS jobs and machines with a complete trial. Plain `python3`; it reads, it never writes. |
| `data/` | `ebikes.csv`, the e-bike data of lab 6 (used by steps 4 to 6), and the tables of the hand-in: `ex11_jobs_train.csv.gz`, `ex11_jobs_test.csv.gz`, described in `ex11_jobs_README.txt`. |
| `AGENT.md` | A brief for your AI agent (on your laptop) before it works on MetaCentrum for you. |
| `.claude/skills/metacentrum/` | A skill for Claude Code (other agents can read its `SKILL.md` as a file): how to run and watch jobs here, step by step. |
| `docs/` | Short MetaCentrum documentation for your AI agent (system, jobs, software, troubleshooting, links); start with `docs/README.md`. Also a cheat sheet for you: `docs/troubleshooting.md`. |

Every job is submitted **from its own folder** on a frontend (`cd 01_cpu_job`,
`qsub job.pbs`); its output files `<name>.o<ID>` / `<name>.e<ID>` and its
`results/` appear there, the output files only when the job has ended.

**The hand-in** is your private copy, with two folders you add: `guided/`
(the outputs of the guided steps) and `handin/`, next to `data/` (the job
scripts take the tables from `../data`). The lab page says what to build in
`handin/` and what is checked; the job scripts of steps 5 and 6 are a good
starting point. `.gitignore` leaves job outputs and `results/` out everywhere
except in `guided/`.

Ground rules: compute only in jobs, never on the frontend; ask for small
resources and short walltimes; `qdel <ID>` what you no longer need.

**Line endings:** scripts must keep Unix line endings. If you edit a `.pbs` or
`.sh` file on Windows, save it with LF (WinSCP's editor and VS Code can), or
repair it on the frontend with `sed -i 's/\r$//' job.pbs`.
