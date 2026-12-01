# Links

The official user documentation is <https://docs.metacentrum.cz/en/docs/welcome>
(English, with an "Ask AI" assistant). Some of its pages are older than
others: where a page contradicts these notes or another page, prefer the newer
statement and the live system. All links answered on 26 November 2026.

## Access and accounts

- <https://docs.metacentrum.cz/en/docs/access/log-in> - logging in, frontends, Kerberos ticket (10 h).
- <https://docs.metacentrum.cz/en/docs/access/security/kerberos> - Kerberos on your own computer, `kinit`, ticket lifetimes.
- <https://docs.metacentrum.cz/en/docs/access/account> - registration, yearly renewal.
- <https://docs.metacentrum.cz/en/docs/access/terms> - terms of use.
- <https://metavo.metacentrum.cz/ssh_known_hosts.fp> - SSH host-key fingerprints of the frontends.

## Infrastructure and data

- <https://docs.metacentrum.cz/en/docs/computing/infrastructure/frontends> - list of frontends and their home storages.
- <https://docs.metacentrum.cz/en/docs/computing/infrastructure/frontend-storage> - how frontends and storages relate.
- <https://docs.metacentrum.cz/en/docs/computing/infrastructure/storages> - storage servers, paths, backup classes.
- <https://docs.metacentrum.cz/en/docs/computing/infrastructure/scratch-storages> - scratch types, `$SCRATCHDIR`, cleaning.
- <https://docs.metacentrum.cz/en/docs/data/quotas> - quotas, the 1 GB root/`/tmp` quota.
- <https://docs.metacentrum.cz/en/docs/data/large-data> - moving data, `scp`/`rsync`, storage servers.

## Jobs

- <https://docs.metacentrum.cz/en/docs/computing/run-basic-job> - getting started: job script, scratch pattern, examples, troubleshooting table.
- <https://docs.metacentrum.cz/en/docs/computing/advanced> - advanced guide: resources, exit statuses, interactive jobs.
- <https://docs.metacentrum.cz/en/docs/computing/resources/resources> - everything that can go into `select`.
- <https://docs.metacentrum.cz/en/docs/computing/resources/queues> - queues, routing, `qstat -Q -f`.
- <https://docs.metacentrum.cz/en/docs/computing/resources/pbs-commands> - PBS commands, `pbsnodes`, `qdel -W force`.
- <https://docs.metacentrum.cz/en/docs/computing/resources/fairshare> - how priority is computed.
- <https://docs.metacentrum.cz/en/docs/computing/jobs/job-tracking> - job states, output of a running job.
- <https://docs.metacentrum.cz/en/docs/computing/jobs/finished-jobs> - finished jobs, `pbs-get-job-history`.
- <https://docs.metacentrum.cz/en/docs/computing/jobs/job-arrays> - job arrays.
- <https://docs.metacentrum.cz/en/docs/computing/jobs/trap-command> - `trap` and `clean_scratch`.
- <https://docs.metacentrum.cz/en/docs/computing/jobs/extend-walltime> - `qextend`.
- <https://docs.metacentrum.cz/en/docs/computing/jobs/modify-job-attributes> - `qalter`; obsolete `gpu_cap=cudaXX`.
- <https://docs.metacentrum.cz/img/meta/tutorials/PBS_cheatsheet.pdf> - one-page PBS cheat sheet (PDF).

## GPUs and software

- <https://docs.metacentrum.cz/en/docs/computing/gpu-comput/gpu-job> - GPU jobs: `ngpus`, `gpu_cap`, `gpu_mem`.
- <https://docs.metacentrum.cz/en/docs/computing/gpu-comput/clusters> - GPU clusters and cards (not complete).
- <https://docs.metacentrum.cz/en/docs/computing/gpu-comput/nvidia> - NGC images on `/cvmfs` (partly outdated: ignore its `cuda60`).
- <https://docs.metacentrum.cz/en/docs/software/containers> - Singularity/Apptainer.
- <https://docs.metacentrum.cz/en/docs/software/modules> - modules.
- <https://docs.metacentrum.cz/en/docs/software/install-software> - installing software, `pip --user`, Conda/Mamba.
- <https://docs.astral.sh/uv/> - uv (not MetaCentrum documentation).
- <https://optuna.readthedocs.io/en/stable/reference/generated/optuna.storages.journal.JournalFileBackend.html> - Optuna journal file storage (the shared study of the hand-in).

## Web tools and status

- <https://my.metacentrum.cz/> - myMetaCentrum (login): jobs, machines, queues, quotas.
- <https://my.metacentrum.cz/qsub-assembler> - Qsub assembler: build a request, see matching machines.
- <https://docs.metacentrum.cz/en/docs/computing/my-metacentrum> - what myMetaCentrum shows.
- <https://metavo.metacentrum.cz/en/state/> - live load of the grid.
- <https://metavo.metacentrum.cz/en/news/outages.jsp> - outages.
- <https://docs.metacentrum.cz/en/docs/news> - news (changes of frontends, storages, rules).
- <https://ondemand.metacentrum.cz/> - Open OnDemand (browser access, login).
- <https://docs.metacentrum.cz/en/docs/graphical/ondemand> - OnDemand documentation.

## Help

- <https://docs.metacentrum.cz/en/docs/support/faqs> - FAQ.
- <https://docs.metacentrum.cz/en/docs/support/faqs-content/cgroup-memsw-limit-exceeded> - job killed for memory.
- <https://docs.metacentrum.cz/en/docs/support/faqs-content/no-space-left> - no space left on device.
- <https://docs.metacentrum.cz/en/docs/support/faqs-content/disk-quota-install> - quota errors during installs.
- <https://docs.metacentrum.cz/en/docs/support/faqs-content/no-kerb-credenials> - missing Kerberos credentials.
- <https://docs.metacentrum.cz/en/docs/support> - user support (`meta@cesnet.cz`, for the user).
- <https://github.com/CESNET/metacentrum-hands-on> - CESNET's hands-on tutorials.
