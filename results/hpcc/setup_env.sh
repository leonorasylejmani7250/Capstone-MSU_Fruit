#!/bin/bash --login
# Build the environment of the results folder on the MSU HPCC, once per person.
# hpcc/setup.sh in the repository folder runs this script. It can also be run by itself,
# on a development node (those have internet access):
#
#    ssh dev-amd24-h200
#    cd ~/Capstone-MSU_Fruit/results
#    bash hpcc/setup_env.sh
#
# It makes one folder, ~/envs/fruit_results: a conda environment with Python 3.12, the
# packages of requirements.txt and gh, GitHub's command line. No PyTorch and no model:
# the scripts of this folder read the leaderboard table, draw the results page from it
# and publish the page. It takes a few minutes and is safe to run again.
#
# How to change the environment: hpcc/README.md in the repository folder, "The
# environments".

# Stop at the first command that fails. (No -u: conda's activate scripts read unset
# variables.)
set -eo pipefail

# This folder, wherever this script is run from.
CODE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RESULTS_ENV_DIR="${RESULTS_ENV_DIR:-$HOME/envs/fruit_results}"

# Make conda available: unload the modules every login starts with, load Miniforge3, and
# let `conda activate` work inside this script.
module purge
module load Miniforge3
eval "$(conda shell.bash hook)"

# 1. The conda environment, created only when it is not there yet.
if [ ! -x "$RESULTS_ENV_DIR/bin/python" ]; then
    conda create -y -p "$RESULTS_ENV_DIR" python=3.12 pip
fi
conda activate "$RESULTS_ENV_DIR"
python -m pip install --upgrade pip

# 2. The packages of requirements.txt.
python -m pip install -r "$CODE_DIR/requirements.txt"

# 3. gh, GitHub's command line. With it publish.py pushes the results page and puts the
# leaderboard on the round's release from the HPCC, so a round needs no second computer.
# gh is a program and not a Python package: conda fetches it from conda-forge, where
# Python came from.
if [ ! -x "$RESULTS_ENV_DIR/bin/gh" ]; then
    conda install -y -p "$RESULTS_ENV_DIR" -c conda-forge gh
fi

# 4. Check: a missing package fails here and not when the figures are drawn.
python -c "
import matplotlib, numpy, PIL
print('matplotlib', matplotlib.__version__, '· numpy', numpy.__version__, '· ok')
"
gh --version | head -n 1
echo "Next: log in to GitHub once (hpcc/README.md, step 1). Then, after a new" \
    "leaderboard: results/README.md"
