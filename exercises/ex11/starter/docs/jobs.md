# Jobs

## A job script as written in this starter

```bash
#!/bin/bash
# A comment line above each directive: PBS does not allow a comment after it.
#PBS -N pi_small
#PBS -l select=1:ncpus=1:mem=1gb:scratch_local=1gb
#PBS -l walltime=0:02:00
# no queue: PBS picks one by the walltime (and the number of GPUs)

trap 'clean_scratch' EXIT          # empty the scratch whatever happens
trap 'exit 143' TERM               # on SIGTERM (qdel, limit) end with exit code 143; EXIT trap cleans
test -n "$SCRATCHDIR" || { echo >&2 "SCRATCHDIR is not set"; exit 1; }

cp "$PBS_O_WORKDIR/estimate_pi.py" "$SCRATCHDIR/" || exit 2      # copy in
cd "$SCRATCHDIR" || exit 2
python3 estimate_pi.py --samples 2000000 --out result.txt        # compute
status=$?
mkdir -p "$PBS_O_WORKDIR/results"                                # copy back
cp result.txt "$PBS_O_WORKDIR/results/pi_${PBS_JOBID%%.*}.txt" \
    || { echo >&2 "copy back failed, scratch kept: $(hostname -f):$SCRATCHDIR"; export CLEAN_SCRATCH=false; }
exit $status
```

- Options given on the `qsub` command line override the `#PBS` lines [doc].
- The docs show `trap 'clean_scratch' EXIT TERM`. The starter splits it into
  the two lines above: with the documented form bash continues the script after
  SIGTERM and prints misleading messages. Keep the starter's form.
- `CLEAN_SCRATCH=false` keeps the scratch when the copy back fails (from
  CESNET's own examples; not yet confirmed on the grid). Then
  `go_to_scratch <ID>` within 24 h.
- Name output files by `${PBS_JOBID%%.*}` (the job number) so parallel jobs
  never overwrite each other. In an array that number contains `[N]`.

### `select` and walltime

`-l select=<chunks>:<resource>=<value>:...` (one chunk = one machine; keep 1
unless the program uses MPI). Values are per chunk [doc].

| Resource | Meaning | Default [doc] |
| --- | --- | --- |
| `ncpus=2` | CPU cores | 1 |
| `mem=4gb` | RAM for all processes of the job | 400 MB |
| `scratch_local=4gb` | local scratch (also `scratch_ssd`, `scratch_shm=true`) | none |
| `ngpus=1` | GPU cards; routes the job to a GPU queue | 0 |
| `gpu_cap=compute_80` | minimum compute capability (8.0 = Ampere or newer) | |
| `gpu_mem=16gb` | minimum GPU memory | |
| `vnode=^<node>` | exclude one node [obs: accepted]; `vnode=<node>` asks for it | |
| `cluster=<name>` | only that cluster; `cluster=^<name>` avoids it [doc] | |

- `-l walltime=h:mm:ss` is job-wide; default **24 h** [doc]. Always set it:
  short walltimes start sooner.
- Queues: no `-q`. The walltime chooses the queue. [obs] A 2-minute CPU job
  went to `q_2h` and was moved to `p2e_1d`; a GPU job went to `gpu`. Queue
  names and limits: `qstat -q`, `qstat -Q -f <queue>@pbs-m1.metacentrum.cz`.
- `gpu_cap=cudaXX` (e.g. `cuda60`) is obsolete and such a job never starts
  [doc]; some doc pages still show it. Use `compute_XY`.
- The starter's requests: step 1 `ncpus=1:mem=1gb:scratch_local=1gb`, 2 min;
  step 4 `ncpus=2:mem=4gb:scratch_local=4gb`, 20 min (GPU variant `mem=8gb`
  plus `ngpus=1:gpu_cap=compute_80`); step 5 `ncpus=2:mem=2gb:scratch_local=2gb`,
  15 min; step 6 the same per sub-job. A worker of the hand-in study needs
  `ncpus=2:mem=4gb:scratch_local=2gb` (one fit on the whole table peaked at
  about 2 GB [obs]); keep its walltime at least its time budget plus about
  10 minutes (installation and one trial).

### Variables inside a job

`$PBS_O_WORKDIR` (folder where `qsub` ran), `$PBS_JOBID`, `$SCRATCHDIR`,
`$PBS_NUM_PPN` (= ncpus [obs: set]), `$PBS_ARRAY_INDEX` (arrays),
`$CUDA_VISIBLE_DEVICES` (set in GPU jobs, empty in CPU jobs [obs]; may hold
GPU UUIDs, not integers [doc]). Set `OMP_NUM_THREADS` to the ncpus, otherwise
numpy/scikit-learn may use every core of the node; and
`export TMPDIR="$SCRATCHDIR"` (steps 4 to 6 do both).

## Submitting, watching, cancelling

```bash
cd 01_cpu_job && qsub job.pbs   # prints the job ID; submit from the job's own folder
qstat -u $USER                  # my queued and running jobs (S column: Q, R, ...)
qstat -xu $USER                 # also jobs finished in the last 24 h
qstat -f <ID>                   # all attributes of a queued/running job
qstat -xf <ID>                  # the same for a finished job
qstat -xf <ID> | grep -E 'Exit_status|resources_used|exec_host|comment'
qstat -t <ID>                   # sub-jobs of an array
qdel <ID>                       # cancel; qdel -W force <ID> for a stuck job
pbs-get-job-history <ID>        # script and output of a job older than 24 h [doc]
```

- States [doc]: `Q` queued, `H` held, `R` running, `E` exiting, `F` finished
  (`-x` only), `X` finished sub-job. [obs] After `qdel`, a job can stay in `E`
  for minutes.
- Output [doc]: `<name>.o<number>` (stdout) and `<name>.e<number>` (stderr) in
  the submit folder, **written when the job ends**. Array sub-jobs:
  `<name>.o<number>.<index>` [obs]. Read `.e` first when something failed.
- While running, stdout is in `/var/spool/pbs/spool/<ID>.OU` on the node
  (`qstat -f <ID> | grep exec_host`, then `ssh <node> tail <that file>`).
  Keep prints small: big `.OU`/`.ER` files fill a node quota [doc].
- Polling: no more than once a minute; prefer reading a file over asking the
  scheduler: `python3 collect.py` for the array of step 6,
  `python3 check_study.py <journal>` for a shared Optuna study (see `../AGENT.md`).

### Exit statuses

| `Exit_status` | Meaning | Seen |
| --- | --- | --- |
| `0` | normal end | [obs] |
| `1`-`255` | the script's own exit code | |
| `-29` | walltime exceeded; the output says `=>> PBS: job killed: walltime <used> exceeded limit <limit>` (seconds) | [obs] |
| `-27` | memory exceeded ("Cgroup memsw limit exceeded") | [doc] |
| `-25` | more CPUs used than requested | [doc] |
| `-23` | missing Kerberos credentials | [doc] |
| `271` | killed by SIGTERM (256+15), e.g. `qdel` of a running job | [obs] |

Negative = PBS killed it; `>= 256` = a signal (subtract 256). Interactive
jobs always return 0 [doc].

### What a job really used

`qstat -xf <ID> | grep resources_used` gives `cput`, `mem`, `ncpus`,
`walltime` (GPU jobs also `gpupercent`, `gpumemmaxpercent`). Compare with
`Resource_List.*`. `cput` near `walltime` x ncpus = busy; `cput` near zero for
a running job = it waits (I/O, lock, broken node). myMetaCentrum shows the same
with efficiency hints.

## Sizing a request

[doc] "Ask for a little more than the job needs, not as much as possible."
Run one small pilot, read `resources_used`, request the measured values plus
20-30 %. Too little: the job is killed and the work is lost. Too much: it waits
longer and lowers the user's fairshare. A single-threaded program gains nothing
from more `ncpus`. For the walltime, measure the rate of a small run (work
units per second) and scale it: a job of N units at r units/s needs N/r
seconds, plus the margin.

## Several jobs

```bash
# one variable per job: the script reads $index
for i in 0 1 2 3; do qsub -v "index=$i" job.pbs; done

# job array: one ID, sub-jobs [0]..[3]; the script reads $PBS_ARRAY_INDEX
qsub -J 0-3 job.pbs
qstat -t '<number>[]'            # the sub-jobs, one line each
```

- [doc] Resources in an array are per sub-job. `-J 2-7:2` gives 2, 4, 6.
- [doc] The array is `<number>[].pbs-m1.metacentrum.cz`, its sub-jobs
  `<number>[1].pbs-m1...`; inside a sub-job `$PBS_JOBID` is the sub-job's ID
  and `$PBS_ARRAY_ID` the array's. `qdel '<number>[]'` cancels the whole array.
- [obs] Both forms work; array results of step 4 land in
  `results/<number>[0]/`. Output files of sub-jobs: `<name>.o<number>.<index>`.
- Step 6 (`06_job_array/`) writes one file per index, `results/<index>.json`;
  a single lost index is run again with `qsub -v "index=<i>" job.pbs`.
- Dependencies [doc]: `qsub -W depend=afterok:<ID> next.pbs`.

## Interactive jobs

```bash
qsub -I -l select=1:ncpus=2:mem=2gb:scratch_local=1gb -l walltime=0:15:00
# "job ... ready" -> a shell on a compute node; leave with exit
```

- [doc] Ends at `exit`, at the walltime, or **when the connection to the
  frontend drops**. Must be connected to within 3 h of its start.
- For a human testing things. An agent driving commands through `plink`
  cannot hold an interactive shell; use batch jobs.

## Changing jobs

- `qalter` changes a queued job (rewrite the whole `-l` attribute) [doc].
- `qextend <ID> <hh:mm:ss>` extends a running job, limited to 20 times and
  1440 CPU-hours per 30 days [doc]. Ask the user first.
- Excluding a node (broken storage, see `troubleshooting.md`): `qdel` the jobs,
  add `:vnode=^<node>` to the `select` line, resubmit [obs].
