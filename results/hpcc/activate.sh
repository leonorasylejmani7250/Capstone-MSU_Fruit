# Use the scripts of the results folder in a terminal on the HPCC (a development node,
# or OnDemand's terminal):
#
#    cd ~/Capstone-MSU_Fruit/results
#    source hpcc/activate.sh
#    python make_figures.py
#
# It puts this folder's environment first on the PATH, so that `python` and `gh` are
# its own. Until hpcc/setup_env.sh has built it, the SAM 2.1 environment stands in: it
# has the packages that draw the page, but not gh, which publishes it, and two lines say
# so. That lasts until the terminal is closed, and no file is changed.

# This folder's own environment if it has been built, else the one whose place is
# ENV_DIR in sam2_pipeline/hpcc/config.sh.
RESULTS_ENV_DIR="${RESULTS_ENV_DIR:-$HOME/envs/fruit_results}"
if [ ! -x "$RESULTS_ENV_DIR/bin/python" ]; then
    echo "No environment at $RESULTS_ENV_DIR yet: the SAM 2.1 environment stands in." \
        "To build this folder's own, on a development node: bash hpcc/setup_env.sh"
    RESULTS_ENV_DIR="$(
        source "$(dirname "${BASH_SOURCE[0]}")/../../sam2_pipeline/hpcc/config.sh" \
            && echo "$ENV_DIR"
    )"
fi
if [ -x "$RESULTS_ENV_DIR/bin/python" ]; then
    # Unload the modules every login starts with: their Python packages would otherwise
    # be found before the environment's.
    module purge > /dev/null 2>&1
    unset PYTHONPATH
    export PATH="$RESULTS_ENV_DIR/bin:$PATH"
    echo "$(basename "$RESULTS_ENV_DIR") environment active for results ·" \
        "$(python --version 2>&1) · $RESULTS_ENV_DIR"
    if ! command -v gh > /dev/null 2>&1; then
        echo "gh is not in it, so publish.py cannot run yet. This folder's own" \
            "environment has gh: bash hpcc/setup_env.sh, on a development node"
    fi
else
    echo "No environment at $RESULTS_ENV_DIR either. Build them once, on a" \
        "development node: bash hpcc/setup.sh in ~/Capstone-MSU_Fruit" >&2
fi
