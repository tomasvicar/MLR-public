# Step 2: a few minutes in an interactive job

An interactive job gives you a shell **on a compute node** instead of running a
script. Use it for testing and looking around, never for long computations.

```bash
# on the frontend, in this folder: ask for a small machine for 15 minutes (-I is a capital i)
cd ~/MLR-metacentrum-starter/02_interactive
qsub -I -l select=1:ncpus=2:mem=2gb:scratch_local=1gb -l walltime=0:15:00
# ... "qsub: waiting for job ... to start", then "job ... ready":
# the prompt now shows the name of a compute node
cd $PBS_O_WORKDIR   # back to this folder: ~ on a node in another city is that city's home
```

Waiting for long? `Ctrl-C` cancels the request; try again with `ncpus=1`.

Look around **inside the job** (each line is one command). Find out: which node
you got, whether `nproc` and `free -g` show your request or the whole machine,
where your scratch is, and which PyTorch containers exist.

```bash
hostname                            # which node you got (compare with the frontend)
echo $PBS_JOBID                     # your job
echo $SCRATCHDIR; df -h $SCRATCHDIR # your scratch directory and its size
nproc                               # cores this shell may use; it obeys OMP_NUM_THREADS ...
echo $OMP_NUM_THREADS               # ... which PBS sets
nproc --all                         # all cores of the node
free -g                             # memory in GB
qstat -f $PBS_JOBID | grep -E 'Resource_List|exec_host'   # what you asked for, where it runs
python3 --version                   # the plain Python of the node (no numpy, no torch)
ls /cvmfs/singularity.metacentrum.cz/NGC/ | grep -i pytorch   # the PyTorch containers of step 4
```

**Checked in the hand-in.** Before you leave, save the outputs (still inside
the job) and write your answers to the four questions into `guided/README.md`
of the hand-in, with `step2_outputs.txt` in `guided/step2/`:

```bash
cd $PBS_O_WORKDIR
{ hostname; echo $PBS_JOBID; echo $SCRATCHDIR; df -h $SCRATCHDIR; nproc; echo $OMP_NUM_THREADS; nproc --all; free -g
  qstat -f $PBS_JOBID | grep -E 'Resource_List|exec_host'
  ls /cvmfs/singularity.metacentrum.cz/NGC/ | grep -i pytorch; } 2>&1 | tee step2_outputs.txt
```

Leave with **`exit`** (or `Ctrl-D`). That ends the job and frees the machine;
the prompt shows the frontend again.

- The job also ends when the walltime runs out **or when your connection to the
  frontend drops** (laptop goes to sleep, Wi-Fi changes).
- Do not keep an interactive job open "for later": it blocks the machine for
  others and counts against your priority (fairshare).
