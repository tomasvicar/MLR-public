# The system

## What it is

- [doc] MetaCentrum is the Czech national grid, run by CESNET and CERIT-SC
  within e-INFRA CZ. Free for students and staff of Czech academic institutions,
  for research and teaching. The grid is many clusters with different owners,
  scheduled by one **OpenPBS** server, with home directories on NFSv4 storage.
- Four pieces [doc]: **frontend** (login server: edit, submit, check),
  **home directory** (permanent, on a network storage), **compute node** (runs
  jobs; you cannot log in to run things there directly), **scratch** (fast
  temporary disk on the node, `$SCRATCHDIR`).

```text
laptop --ssh--> frontend --qsub--> PBS server pbs-m1 --> compute node ($SCRATCHDIR)
                   |                                         |
                   +---- /storage/<city>/home/<login> -------+   (mounted on both)
```

## Frontends

[doc] All run Debian 12. Pick one close to you; all reach all storages.

| Frontend | Home storage | Note |
| --- | --- | --- |
| `skirit.metacentrum.cz` | `/storage/brno2` | used in this lab [obs] |
| `perian.metacentrum.cz` | `/storage/brno2` | same home as skirit |
| `skirit-lite.metacentrum.cz` | `/storage/brno2` | quick job management only |
| `tarkil.metacentrum.cz` | `/storage/praha1` | Prague |
| `zenith.metacentrum.cz` | `/storage/brno12-cerit` | CERIT-SC |

Others exist (charon, elmo, nympha, tilia, ...); see `links.md` -> frontends.

- **Allowed** [doc]: editing files, small data inspection and copying,
  preparing and submitting jobs, `qstat`, very short compilations.
- **Not allowed** [doc]: long or demanding computations, training, large data
  transfers, VS Code server, heavy container use. "Anything heavier must run as
  a job, otherwise it will be stopped." Reading a small file with the frontend's
  `python3` (as `collect.py` of step 6 and `check_study.py` do) is fine.
- [obs] skirit: `python3` is 3.13 (standard library only, no matplotlib), no
  `uv`, `git` works. `tmux` is not documented; do not depend on it.

## Compute nodes

- [doc] Debian Linux. Many clusters; you do not choose the node, PBS chooses
  one that has the requested resources. Node properties (CPU, memory, GPUs,
  scratch) are listed in myMetaCentrum -> Machines, or `pbsnodes -v <node>`.
- [obs] Nodes have a plain `python3` (3.13 in November 2026) without numpy or
  torch; internet access works (pip, `curl` of the uv installer); `/cvmfs` is
  mounted on CPU and GPU nodes.
- [obs] PBS packs small jobs: 16 one-CPU jobs landed on 7 machines, 20 on 8.
- [obs/doc] You may `ssh <node>` from a frontend to a node where your job is
  running (Kerberos, no password), e.g. to `tail` the spool or `ps -u $USER f`.
  Read only; do not compute there.

## Storage

- Home: `/storage/<city>/home/<login>`, NFSv4, mounted on every frontend and
  node [doc]. On skirit/perian: `/storage/brno2/home/<login>` [obs]. In a job,
  refer to the submit folder with `$PBS_O_WORKDIR` (an absolute `/storage/...`
  path), not `$HOME`.
- [doc] Any `/storage/<city>` is reachable by `cd` from any frontend.
- [doc] Quotas on volume **and number of files**; values are shown at login
  and in myMetaCentrum (no numbers are published). Many small files (a Python
  environment: ~21 k files [obs]) do not belong in the home; keep them in the
  scratch.
- [doc] Backup: daily snapshots kept 2 weeks on the same hardware (brno2:
  class 2). Not for sensitive data (medical, NDA).
- [doc] Since 5 October 2026 home directories are private to the owner.
- Moving data [doc]: up to ~50 GB / 500 files through a frontend (`scp`,
  `rsync`, WinSCP with SFTP, `pscp`); more goes straight to
  `storage-<city>.metacentrum.cz`. `wget` on a frontend downloads into the home.
- [obs] The storage can be slow at times (from 32 kB/s to 1.7 MB/s on one
  morning) and accepts only about 12 small locked writes per second from all
  writers together (see `troubleshooting.md`, journal).

## Scratch

- [doc] Must be **requested** (`scratch_local=1gb` in `select`); there is no
  default type. Without it, `$SCRATCHDIR` points to a small slow directory on
  the node's system disk.
- Types [doc]: `scratch_local` (local disk, the default choice),
  `scratch_ssd` (SSD, not on all nodes), `scratch_shm=true` (in RAM, counts
  against `mem`).
- [doc] Only the contents of `$SCRATCHDIR` are writable. Uncleaned scratch is
  deleted after at most 14 days; not backed up. `clean_scratch` empties it;
  `go_to_scratch <ID>` on a frontend enters a kept scratch within 24 h.
- [doc] `/tmp` on a node has a ~1 GB quota: `export TMPDIR="$SCRATCHDIR"`.

## Kerberos and authentication

- [doc] Login is by **password** over SSH; SSH keys are not accepted on
  frontends. The login creates a **Kerberos ticket**, valid **10 hours**; it
  authenticates `qsub`, storage access and `ssh` between machines.
  Check with `klist`; the user renews with `kinit` (asks for the password).
- [doc] Since February 2026 PBS commands **prompt for a password** when the
  ticket is missing. Without a ticket: "No Kerberos credentials found" from
  `qsub`, "Permission denied" on another storage; exit status `-23` for jobs.
- An open SSH connection is not a valid ticket: a shared connection can stay
  up after the ticket expired. An agent never answers a password prompt and
  never runs `kinit`; it stops and asks the user (see `../AGENT.md`).
- [obs] Through PuTTY connection sharing `klist` shows `Principal: <login>@META`.

## PBS server

- [doc] One server, `pbs-m1.metacentrum.cz` (OpenPBS; some pages say PBS
  Pro). Job IDs: `12345678.pbs-m1.metacentrum.cz`; arrays
  `12345678[].pbs-m1.metacentrum.cz`.
- [doc] Jobs go to the routing queue `default` and are routed by walltime and
  number of GPUs; do not name a queue. Fairshare: recent heavy use lowers
  your priority for weeks; jobs do not start in submission order.

## Where to look things up

- **my.metacentrum.cz** (login required): my jobs with used vs. requested
  resources and efficiency hints, queues, machines, storage quotas, and the
  **Qsub assembler** (pick resources, see how many machines match).
- Live load and outages: `links.md`.
- Open OnDemand (`ondemand.metacentrum.cz`): files, a shell and Jupyter in
  the browser, for the user; not needed by an agent.

## Account and rules that matter to an agent

- [doc] Accounts are personal; never shared; passwords never given to anyone
  or anything. Accounts expire every year on 2 February unless renewed.
- [doc] The scheduler must never be bypassed: all computing goes through PBS.
- [doc] Ask for what the job needs (unused resources block others and lower
  fairshare). Cancel what is no longer needed.
- The user's own limits for the agent (CPUs, memory, walltime, number of
  jobs, no GPU) are in `../AGENT.md` and override anything here.
- Support: `meta@cesnet.cz` (English), for the user, not for the agent.
