# Software on the nodes

A node has a plain `python3` without numpy or torch [obs]. Two ways to get a
Python environment, both used inside a **job**, never on the frontend: a
container (sections 1 and 2: the image, plus `pip` for what it lacks) or `uv`
(section 3). Modules only if needed.

## 1. Containers (step 4): NVIDIA's PyTorch image

- [doc] The tool is Singularity (Apptainer), command `singularity`. NVIDIA NGC
  images are pre-converted on CVMFS: `/cvmfs/singularity.metacentrum.cz/NGC/`
  (PyTorch, TensorFlow, ...), named `PyTorch:YY.MM-py3.SIF`, released monthly.
- [doc] `/cvmfs` is automounted: `ls /cvmfs/singularity.metacentrum.cz` first.
- [doc] Home and `/storage` are bound into the container by default; bind the
  scratch yourself with `-B "$SCRATCHDIR"`.
- [doc] `--nv` makes the GPU visible inside the container; without it torch
  sees no GPU.
- [obs] Newest image in November 2026: `PyTorch:26.06-py3.SIF`; `/cvmfs` is
  mounted on CPU nodes too; the whole step 4 job took 43 s on a CPU node.

```bash
# inside a job (as 04_container_job/job.pbs does it)
ls /cvmfs/singularity.metacentrum.cz > /dev/null
IMAGE=$(ls -d /cvmfs/singularity.metacentrum.cz/NGC/PyTorch:[0-9][0-9].[0-9][0-9]-py3.SIF | sort -V | tail -1)
GPU_FLAG=""; [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && GPU_FLAG="--nv"
singularity exec $GPU_FLAG -B "$SCRATCHDIR" "$IMAGE" bash run_in_container.sh main.py --index 0

# list the images (frontend; listing only)
ls /cvmfs/singularity.metacentrum.cz/NGC/ | grep -i pytorch
```

- The glob `[0-9][0-9].[0-9][0-9]-py3` skips variants such as `-igpu`. To pin
  a version, replace the `IMAGE=$(ls ...)` line of `job.pbs` with
  `IMAGE=<full path of the image>`.
- [doc] Docker images do not run directly (`singularity pull docker://...`
  converts one). Building own images needs special access; not needed here.

## 2. Extra packages with `pip --user` into the scratch

`04_container_job/run_in_container.sh`, inside the container:

```bash
export PYTHONUSERBASE="$SCRATCHDIR/python_packages"
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_BREAK_SYSTEM_PACKAGES=1
python -m pip install --user --quiet --no-cache-dir -r requirements.txt
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())')${PYTHONPATH:+:$PYTHONPATH}"
exec python "$@"          # exec: SIGTERM from PBS reaches Python
```

- [obs] Works: the node has internet; pip skips what the image already has.
- Packages go to the scratch, so each job starts clean and the home quota (file
  count) is untouched. `TMPDIR="$SCRATCHDIR"` avoids the ~1 GB `/tmp` quota
  ("Disk quota exceeded" during pip) [doc].

## 3. `uv` in the scratch, no container (steps 5 and 6)

`05_agent_job/job.pbs` and `06_job_array/job.pbs`, inside the job:

```bash
export UV_UNMANAGED_INSTALL="$SCRATCHDIR/uv"
export UV_CACHE_DIR="$SCRATCHDIR/uv_cache" UV_PYTHON_INSTALL_DIR="$SCRATCHDIR/uv_python"
export PATH="$SCRATCHDIR/uv:$PATH"
curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null 2>&1
uv venv --quiet --python 3.12 "$SCRATCHDIR/venv"
uv pip install --quiet --python "$SCRATCHDIR/venv/bin/python" -r requirements.txt
"$SCRATCHDIR/venv/bin/python" train.py ...
```

- [obs] Installer ~1 s, venv ~1 s, `optuna scikit-learn pandas` ~9 s; the
  environment is ready 8-66 s after the job start (often 10-30 s). It takes ~0.7 GB and ~21 k
  files: request `scratch_local=2gb` and never put it in the home.
- Not in the docs; `uv` is not installed on the frontends [obs]. Use it for
  CPU-only Python work; for PyTorch/GPU prefer the container.
- To add a package: add it to `requirements.txt` (LF or CRLF both accepted by
  `uv pip` [obs]).

## Modules (only if needed)

[doc] Software is also packed as modules: `module avail python/`,
`module add <name>` (= `module load`), `module list`, `module purge`. A module
loaded on the frontend is **not** loaded in a batch job: put `module add ...`
into the job script (otherwise `command not found`). For Python ML work the
docs point to containers; Conda is via the `mambaforge` module with
environments in an explicit storage prefix. The starter uses neither.

## GPUs

- Ask with `ngpus=1` in `select`, plus `gpu_cap=compute_80` (Ampere or newer,
  what recent NGC images support) and optionally `gpu_mem=16gb`. No `-q`; PBS
  routes it to a GPU queue [doc]. Keep `ncpus` small but enough for data loading.
- [obs] A one-GPU job with `gpu_cap=compute_80` went to the queue `gpu`,
  waited 1 min, got an RTX A4000, torch saw CUDA through `--nv`.
- Why GPU jobs wait: there are far fewer GPUs than CPU cores, they are shared
  by many users, and GPU use counts in fairshare [doc]. No waiting times are
  published; anything from a minute to hours is normal. The Qsub assembler on my.metacentrum.cz
  shows how many machines match a request right now.
- Check inside the job: `nvidia-smi` (the starter prints it when it got a GPU)
  and `torch.cuda.is_available()`. Afterwards: `qstat -xf <ID> | grep gpu`.
- `../AGENT.md` forbids GPU jobs for the agent unless the user asks for one.
