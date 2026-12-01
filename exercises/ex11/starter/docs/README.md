# MetaCentrum documentation for an AI agent

Short, factual notes for a coding agent that works on MetaCentrum for the user
through the user's shared login (see `../AGENT.md` for the connection and the
rules). Read the file that matches your question before guessing or searching
the web. The whole set is short; reading all of it is fine. People may use it
too: `troubleshooting.md` is a good cheat sheet.

| File | Answers |
| --- | --- |
| `system.md` | What MetaCentrum is; frontends and what is allowed there; compute nodes; home storage and scratch; Kerberos ticket; the PBS server; accounts and usage rules. |
| `jobs.md` | Job scripts as written in this starter (`#PBS`, `select=…`, walltime, queues); `qsub`/`qstat`/`qdel`; states, output files, exit statuses; `resources_used`; scratch pattern; `qsub -v`, arrays, interactive jobs; sizing; excluding a node. |
| `software.md` | Containers (Singularity, NGC images on `/cvmfs`, `--nv`); `uv` in the scratch; `pip --user` into the scratch; modules; GPUs. |
| `troubleshooting.md` | Symptom -> cause -> what to do, for the problems met when running this starter. |
| `links.md` | The official documentation pages by topic, one line each. |

## Conventions

- **[obs]** = observed on MetaCentrum while testing this starter in
  November 2026. **[doc]** = stated by the official documentation
  (docs.metacentrum.cz), read in November 2026. Where they differ, [obs] wins.
- Versions, node names, queue names and image tags **change**. Treat any of
  them here as an example and check the live value (`ls`, `qstat`, `pbsnodes`)
  before relying on it.
- `<login>` is the user's MetaCentrum username, `<ID>` a job ID such as
  `12345678.pbs-m1.metacentrum.cz` (the number alone is usually enough).
- Every command below runs **on a frontend**, unless it says "inside a job".
  From the laptop, wrap it as `../AGENT.md` describes.
