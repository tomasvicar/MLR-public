# Brief for an AI agent working on MetaCentrum

Give this file to your coding agent (running on **your laptop**: Windows, Linux
or macOS) before it touches MetaCentrum. It assumes the starter was cloned into
the home folder on MetaCentrum; change the path below if yours is elsewhere.

## What MetaCentrum is

- The Czech national grid: many computers (compute nodes) shared by thousands of users.
- You log in to a **frontend** (login node), e.g. `skirit.metacentrum.cz`. It is only for
  editing files and managing jobs.
- Computations are **jobs**: shell scripts with `#PBS` resource lines, submitted with
  `qsub`, queued by the PBS scheduler, run on a compute node, watched with `qstat`,
  cancelled with `qdel`.
- A job works on its node's local `$SCRATCHDIR` and copies results back to the home
  storage (`/storage/<city>/home/<login>`), which every node and frontend sees.
- This project on MetaCentrum: `~/MLR-metacentrum-starter`. It is reached through my
  open login, as the *Connection* section for this laptop says. The folder you run in
  on the laptop is my private copy of the same project (my hand-in): read `AGENT.md`
  and `docs/` here, run the jobs there, and download results here.

## Documentation

`docs/` in this project holds short notes on MetaCentrum written for you: the
system, job scripts and PBS commands, software (containers, `uv`, GPUs),
troubleshooting and the official links. When you are unsure about anything on
MetaCentrum, read `docs/README.md` first and the file it points to, before
guessing or searching the web. The rules below override anything in `docs/`.

## Connection from a Windows laptop (PuTTY session `meta`)

I keep a PuTTY window logged in to the frontend with connection sharing on.
You reuse that login; you never log in yourself.

- **Commands:** `plink -share -batch meta '<command>'`. It prints the remote output
  and returns the remote exit code. Example:
  `plink -share -batch meta 'cd ~/MLR-metacentrum-starter/06_job_array && python3 collect.py'`
- **First check** `plink -shareexists meta`: exit code 0 means my window is open.
  Otherwise stop and ask me to open it.
- **Quoting:** put the whole remote command in single quotes, so `$USER`, `~` and `*`
  are expanded on MetaCentrum. Use no double quotes inside it; put anything longer
  into a script on MetaCentrum and run that.
- **In Git Bash** (Claude Code's shell on Windows) prefix every `plink` and `pscp` with
  `MSYS_NO_PATHCONV=1`, otherwise an argument starting with `/` becomes a Windows path.
- **Files:** upload `pscp -batch -r <local folder> meta:<remote folder>/`, download
  `pscp -batch meta:<remote file> <local folder>`; remote paths are relative to the
  home. `pscp` copies bytes unchanged: `.sh` and `.pbs` files must have LF line endings.
- Never use `ssh`, `scp` or a plain `plink meta`: they open a new login.
- Always keep `-batch`: without it `plink` would ask for my password.
- If `plink` or `pscp` prints `FATAL ERROR: Cannot answer interactive prompts in batch
  mode` or `Cannot confirm a host key in batch mode`, my window is closed. Stop and
  tell me; do not retry.

## Connection from Linux or macOS (OpenSSH host `meta`)

My `~/.ssh/config` has a host `meta` with connection sharing, and I logged in
once with `ssh meta` in my own terminal. You reuse that login.

- **Commands:** `ssh -o BatchMode=yes meta '<command>'`. Example:
  `ssh -o BatchMode=yes meta 'cd ~/MLR-metacentrum-starter/06_job_array && python3 collect.py'`
- **First check** `ssh -O check meta`: exit code 0 ("Master running") means my login
  is open. Otherwise stop and ask me to run `ssh meta`.
- **Quoting:** the whole remote command in single quotes, as above.
- **Files:** upload `scp -o BatchMode=yes -r <local folder> meta:<remote folder>/`,
  download `scp -o BatchMode=yes meta:<remote file> <local folder>`.
- Always keep `-o BatchMode=yes`: with it `ssh` fails instead of asking for my
  password. `Permission denied` means my login is closed. Stop and tell me; do not retry.

## Rules

- **Never compute on the frontend.** No training, no pip installs, nothing that takes
  more than a few seconds of CPU there; every computation goes through `qsub`.
  `python3 collect.py` and `python3 check_study.py` are fine (they only read small files).
- **Small CPU jobs only:** `select=1`, at most 2 CPUs, 4 GB memory, walltime at most
  1 hour; **no GPU** (`ngpus`) unless I ask for one. At most **24 jobs** queued or
  running at once; every sub-job of an array counts as one job (`qsub -J 1-8` is 8).
  Ask me before anything bigger.
- **Never ask for, read or type a password.** If any command prompts for a password or
  says a Kerberos ticket is missing or expired: stop, do not answer it, tell me.
  Never read `~/.ssh`, ticket caches or API keys.
- Work only inside the project folder. Results go to its `results/` (or `study/` for a shared Optuna study).
- Read a job script before you submit it, and tell me what it requests (CPUs, memory,
  walltime, how many jobs).
- Submit once. A job in state `Q` is waiting, not broken: do not resubmit it.
- Do not resubmit a failed job before you have read its `.e<ID>` and `.o<ID>` files.
- At the end, `qstat -u $USER`, `qdel` any job of this session that is still queued or
  running (unless I want it to continue), and tell me the job IDs.

## Long runs: submit, then wait politely

Jobs wait in the queue and run for minutes to hours. Do not sit in a tight loop.

1. Submit once (e.g. `qsub job.pbs`, or `qsub -J 1-8 job.pbs` for an array) and note
   the job ID that `qsub` printed. An array has one ID, `<number>[]`; its sub-jobs are
   `<number>[1]`, `<number>[2]`, ...
2. Poll **once a minute at most** (`sleep 60` before each check; every few minutes is
   better for long runs). If your tool refuses a `sleep` in the foreground, run the
   wait-and-check command in the background and continue when it reports back; do
   not end your turn while jobs are still running. Prefer a check that reads a file
   over one that asks the scheduler: in `06_job_array` `python3 collect.py` (how many
   results are back), for a shared Optuna study `python3 check_study.py <journal>`
   (in the project root); `qstat -u $USER` only now and then (`qstat -t '<number>[]'`
   lists the sub-jobs of an array).
3. After each check, give me a one-line progress report (e.g. "array 12345678[]: 5 of
   8 results back, 3 running", or "140 trials, best 0.912, 16 PBS jobs in the study").
4. A job is **over** when it is no longer in `qstat -u $USER`; `qstat -xu $USER` then
   shows it as `F` (an array when all its sub-jobs ended). Its `.o`/`.e` files appear in
   the folder it was submitted from only then: `<name>.o<number>` for a job,
   `<name>.o<number>.<index>` for a sub-job of an array. A job stuck in `Q` for a long
   time is normal; ask me before changing resources.
5. Then read the `.o` files (and the `.e` files if anything failed), collect the results
   (`python3 collect.py` for the array), and download what I asked for to the laptop.
   Show me the summary.

## When something looks wrong

Read the job's `.e<ID>` and `.o<ID>` files and `qstat -xf <ID>` (`Exit_status`,
`resources_used`), then look the symptom up in `docs/troubleshooting.md` before you
change or resubmit anything.
