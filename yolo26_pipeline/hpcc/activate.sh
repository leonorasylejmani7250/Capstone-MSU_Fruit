# Use the YOLO26 pipeline in a terminal on the HPCC (a development node, or OnDemand's
# terminal):
#
#    cd ~/Capstone-MSU_Fruit/yolo26_pipeline
#    source hpcc/activate.sh
#    python evaluate.py
#
# It puts this folder's environment first on the PATH, so that `python` is its own.
# Until hpcc/setup_env.sh has built it, the SAM 2.1 environment stands in, which holds
# Ultralytics too, and a line says so. That lasts until the terminal is closed, and no
# file is changed. Long runs go to the queue: `sbatch hpcc/run.sb <script> <arguments>`.

# This folder's own environment if it has been built, else the one whose place is
# ENV_DIR in sam2_pipeline/hpcc/config.sh.
YOLO26_ENV_DIR="${YOLO26_ENV_DIR:-$HOME/envs/fruit_yolo26}"
if [ ! -x "$YOLO26_ENV_DIR/bin/python" ]; then
    echo "No environment at $YOLO26_ENV_DIR yet: the SAM 2.1 environment stands in." \
        "To build this folder's own, on a development node: bash hpcc/setup_env.sh"
    YOLO26_ENV_DIR="$(
        source "$(dirname "${BASH_SOURCE[0]}")/../../sam2_pipeline/hpcc/config.sh" \
            && echo "$ENV_DIR"
    )"
fi
if [ -x "$YOLO26_ENV_DIR/bin/python" ]; then
    # Unload the modules every login starts with: their Python packages would otherwise
    # be found before the environment's.
    module purge > /dev/null 2>&1
    unset PYTHONPATH
    export PATH="$YOLO26_ENV_DIR/bin:$PATH"

    # At most 8 CPU threads, unless set already: a development node stops a process
    # after two hours of CPU time, and a thread on each of its cores uses that up in
    # minutes.
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$(n=$(nproc); echo $((n < 8 ? n : 8)))}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"
    echo "$(basename "$YOLO26_ENV_DIR") environment active for YOLO26 ·" \
        "$(python --version 2>&1) · $YOLO26_ENV_DIR"
else
    echo "No environment at $YOLO26_ENV_DIR either. Build them once, on a" \
        "development node: bash hpcc/setup.sh in ~/Capstone-MSU_Fruit" >&2
fi
