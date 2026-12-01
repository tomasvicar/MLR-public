#!/bin/bash
# Runs INSIDE the container, in the copy of the code on the scratch disk:
#   1. pip-installs what requirements.txt lists and the container lacks,
#   2. runs:  python "$@"   (e.g. python main.py --out ... --index 0)
#
# Packages go into the job's scratch disk ($PYTHONUSERBASE), so every job
# starts clean and nothing is installed into your home.
set -e

export PYTHONUSERBASE="$SCRATCHDIR/python_packages"
export PATH="$PYTHONUSERBASE/bin:$PATH"
export PIP_DISABLE_PIP_VERSION_CHECK=1
# Lets pip --user work in images that mark their Python as "externally managed".
export PIP_BREAK_SYSTEM_PACKAGES=1

if [ -f requirements.txt ]; then
    python -m pip install --user --quiet --no-cache-dir -r requirements.txt
fi
# Make sure Python sees the packages just installed (whatever its version is).
export PYTHONPATH="$(python -c 'import site; print(site.getusersitepackages())')${PYTHONPATH:+:$PYTHONPATH}"

exec python "$@"                 # exec: signals from PBS reach Python directly
