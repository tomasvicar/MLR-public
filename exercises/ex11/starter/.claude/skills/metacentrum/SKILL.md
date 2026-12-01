---
name: metacentrum
description: Run and watch jobs on the MetaCentrum grid (PBS) for the user through their shared login - submit with qsub (single jobs and job arrays), wait politely, download the results, diagnose failed jobs. Use whenever the task mentions MetaCentrum, a frontend such as skirit, qsub/qstat/qdel, a .pbs job script, scratch, a job array, a shared Optuna study, or the folders 01_cpu_job ... 06_job_array of this project.
---

# Working on MetaCentrum

You run on the user's laptop. MetaCentrum is reached only through the login the
user keeps open; you never log in yourself and never see a password.

1. **Read `AGENT.md` in the project root first and follow it.** It is the one
   source of the connection commands for this laptop, the rules and limits, and
   how to wait for long runs. Nothing here overrides it.
2. **Check that the user's login is open** the way `AGENT.md` says, before the
   first remote command. If it is not, stop and ask the user to open it.
3. **Facts about MetaCentrum** (the system, job scripts and PBS commands,
   software, links) are in `docs/`; start with `docs/README.md`. Read them
   before guessing or searching the web.
4. **Waiting:** submit once, then poll at most once a minute as `AGENT.md`
   says (*Long runs*), and do not end your turn while jobs still run. The
   `.o`/`.e` files appear only after a job has ended.
5. **When something looks wrong**, look the symptom up in
   `docs/troubleshooting.md` before you change or resubmit anything.
