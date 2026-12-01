# Troubleshooting

Symptom -> cause -> what to do. [obs] = met while running this starter in
November 2026. Before resubmitting anything, read the job's `.e` and `.o`
files and `qstat -xf <ID>`.

### Job killed at its time limit  [obs]

- **Cause:** walltime. `Exit_status = -29`, the output has
  `=>> PBS: job killed: walltime <used> exceeded limit <limit>`,
  `resources_used.walltime` reaches `Resource_List.walltime`.
- **Do:** estimate the run time from a smaller run, add 20-30 %, raise
  `walltime`. More CPUs or memory do not help a single-threaded program.

### Job killed for memory  [doc]

- **Cause:** `Exit_status = -27`, "Cgroup memsw limit exceeded"; or a `Killed`
  line from a process. All processes of the job count.
- **Do:** read `resources_used.mem` of a pilot, request it plus 20-30 % (or
  double it after a kill). A worker of an Optuna study killed this way leaves
  its trial RUNNING (below).

### Job `R`, but `cput` stays near zero and nothing progresses  [obs]

- **Cause:** a node with a broken connection to the storage. Seen on one node
  whose jobs never got past the `cp` of the code: `qstat` shows `R`, the
  walltime grows, `resources_used.cput` stays near 0, the Optuna journal does
  not grow, `ssh <node> 'ps -u $USER f'` shows the process in state `D`.
  Several jobs often hit the same node, because PBS packs small jobs.
  The job scripts of steps 5 and 6 check the storage at their start: on such a
  node they end after about a minute with `Exit_status = 4` and `<node> cannot
  read <folder>: resubmit ...` in the `.e` file.
- **Do:** `qstat -f <ID> | grep exec_host` to get the node; `qdel` its jobs
  (they may stay in `E` for minutes, ending with `Exit_status = 271`); add
  `:vnode=^<node>` to the `select` line (as the comment in `05_agent_job/job.pbs` shows)
  and resubmit. Tell the user which node.

### Optuna study much slower than the workers  [obs]

- **Cause:** the journal file on the storage takes about **12 locked writes
  per second** in total, however many workers write. Each `suggest_*` and
  `set_user_attr` is one write; a trial with 15 parameters costs ~20 writes,
  so ~35 trials a minute at most. Workers then show low `cput` (waiting for the
  lock), and more workers do not help.
- **Also the lock itself:** Optuna's stock `JournalFileSymlinkLock` waits
  longer and longer between attempts (up to 1 s), so with 16+ workers most of
  them slept while the journal was free (seen in November 2026).
- **Do:** make each trial substantial (tens of seconds of fitting), keep the
  number of parameters and user attributes reasonable. Give `JournalFileBackend`
  its own `lock_obj` (a `BaseJournalFileLock` with `acquire()`/`release()`):
  create the lock with `os.symlink` (atomic on NFS), try again after a random
  20-100 ms, and remove a lock left by a killed worker once the same lock file
  (`os.lstat`, not `os.stat`, which follows the link to the journal) has stayed
  unchanged for ~30 s.

### Trials of the study FAIL  [obs]

- **Cause:** an exception in the objective (the worker then ends on its first
  trial). A `qdel` does not cause FAIL: see RUNNING below.
- **Do:** read the worker's `.e<ID>` file. Fix the bug, test it with a short
  pilot job on its own journal (e.g. `pilot/journal.log`), and start a clean
  study: rename `study/` first, because workers that open the study with
  `load_if_exists=True` continue an existing journal.

### A worker finished without any trial  [obs]

- **Cause:** it started after the trial budget of the study was used up. Normal.
- **Do:** nothing; submit a few more workers than the required number, since
  only jobs with a finished trial count.

### `check_study.py` says trials are still RUNNING, but no worker is in `qstat`  [obs]

- **Cause:** a worker died without recording the end of its trial: `qdel` or
  the walltime (PBS sends SIGTERM; plain Python ends at once and Optuna writes
  nothing), SIGKILL, memory, a hung node. These trials never change; they do
  no harm. (Only a worker with its own SIGTERM handler that raises an
  exception inside the objective records them as FAIL.)
- **Do:** treat the study as over when no worker is left in
  `qstat -u $USER`; check the workers' `.e` files and report it.

### `check_study.py`: "no journal ... yet"  [obs]

- **Cause:** no worker has started. **Do:** `qstat -u $USER`; jobs in `Q` are
  waiting, which is normal.

### `collect.py` of step 6 reports missing indexes

- **Cause:** those sub-jobs are still queued or running, or they failed.
- **Do:** `qstat -t '<number>[]'`; when they have ended, read
  `svm_array.e<number>.<index>`; run one lost index again with
  `qsub -v "index=<i>" job.pbs`.

### Job waits in `Q` for a long time  [doc]

- **Cause:** the request is large or specific (GPU, many CPUs, much memory,
  long walltime), or the user's fairshare is low after heavy use.
- **Do:** wait; do not resubmit (a duplicate waits too). Smaller resources and shorter walltime start sooner,
  but ask the user before changing them. GPU jobs routinely wait longer.

### A password prompt, "No Kerberos credentials found", "Permission denied" on /storage  [doc]

- **Cause:** the Kerberos ticket (10 h from login) expired or is missing. Since
  February 2026 PBS commands then ask for a password. A shared connection can
  stay open while the ticket behind it is gone.
- **Do:** stop. Never type or ask for a password, never run `kinit`. Tell the
  user to run `kinit` (or log in again) in their own window.

### `FATAL ERROR: Cannot answer interactive prompts in batch mode`  [obs]

- **Cause:** the user's PuTTY window (the shared login) is closed, or sharing
  is not ticked in the saved session. With the host key not cached the message
  is `Cannot confirm a host key in batch mode`.
- **Do:** stop and tell the user; do not retry. `plink -shareexists meta`
  returns 0 only while the window is open.

### `^M: command not found`, `$'\r': command not found`, qsub "script contains cr, lf"  [doc]

- **Cause:** Windows line endings (CRLF) in a `.sh` or `.pbs` file. `pscp`
  copies bytes unchanged [obs]; the starter's `.gitattributes` keeps LF in a
  Git checkout on Windows [obs].
- **Do:** `sed -i 's/\r$//' <file>` on the frontend, or save with LF.

### A remote command breaks only when sent through `plink`  [obs]

- **Cause:** quoting. `"..."` is expanded on the laptop (`$USER` becomes the
  Windows user); PowerShell 5.1 drops embedded double quotes; Git Bash rewrites
  an argument starting with `/` into a Windows path (`C:/Program: No such file
  or directory`).
- **Do:** the whole remote command in single quotes, no double quotes inside,
  `MSYS_NO_PATHCONV=1` before `plink`/`pscp` in Git Bash; anything longer goes
  into a script on MetaCentrum that you then run.

### The agent's tool refuses `sleep 60` in the foreground  [obs]

- **Do:** run the wait-and-check in the background and continue when it
  reports; do not end the turn while jobs run (see `../AGENT.md`).

### `command not found` for a program inside a job  [doc]

- **Cause:** a module or environment set up on the frontend; jobs start with a
  clean shell. **Do:** set it up inside the job script (`software.md`).

### "No space left on device" / "Disk quota exceeded"  [doc]

- **Cause:** no scratch requested, scratch too small, `/tmp` (~1 GB) used by
  pip or a library, or the home quota (volume or file count).
- **Do:** request `scratch_local`, `export TMPDIR="$SCRATCHDIR"`, keep
  environments and caches in the scratch, check the quota table shown at login.

### Results missing although the job ended with 0

- **Cause:** results written to the scratch were not copied back, or two jobs
  wrote the same file name.
- **Do:** check the copy-back line in `.o`/`.e`; name results by
  `${PBS_JOBID%%.*}`; a kept scratch is reachable with `go_to_scratch <ID>`
  within 24 h [doc].
