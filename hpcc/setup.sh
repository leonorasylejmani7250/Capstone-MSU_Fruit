#!/bin/bash
# Set up one person's account on the MSU HPCC for the pipelines. Run it once, on a
# development node (those have internet access):
#
#    ssh dev-amd24-h200
#    cd ~/Capstone-MSU_Fruit
#    bash hpcc/setup.sh
#
# It links data/videos, data/dataset and data/wgisd to the team's shared folders, builds
# one conda environment for each model and one for results/, about 35 GB under ~/envs,
# and fetches the public WGISD dataset into the shared folder if it is not there yet
# (420 MB, once for the team). It needs no administrator rights, edits no login file
# and submits no jobs. Running it again is safe: it builds what is missing.
#
# hpcc/README.md, "What setup.sh does", lists every step, everything the script leaves
# in the account and how to remove it.

# Stop at the first command that fails.
set -eo pipefail

# The repository folder, wherever this script is run from.
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# One environment for each folder of the repository that has hpcc/setup_env.sh: every
# model's pipeline and results/. A folder added later is found the same way. SAM 2.1
# comes first: the labelling notebook and the last step here use its environment.
FOLDERS=(sam2_pipeline)
for script in "$REPO"/*/hpcc/setup_env.sh; do
    folder="$(basename "${script%/hpcc/setup_env.sh}")"
    if [ -f "$script" ] && [ "$folder" != sam2_pipeline ]; then
        FOLDERS+=("$folder")
    fi
done
STEPS=$(( ${#FOLDERS[@]} + 2 ))

# Every environment is built with the HPCC's own conda. When that does not load, no
# environment can be built, so the script stops here, before it changes anything, and
# shows what the HPCC said.
if ! said="$( (module purge && module load Miniforge3 && conda --version) 2>&1)"; then
    echo "$said" >&2
    echo "The HPCC's conda (the Miniforge3 module) does not load here." >&2
    echo "On a gateway node, go to a development node first: ssh dev-amd24-h200" >&2
    echo "On a development node: hpcc/README.md, \"If something goes wrong\"." >&2
    exit 1
fi

echo "=== Step 1 of $STEPS · hpcc/share_data.sh: link data/videos, data/dataset and" \
    "data/wgisd to the team's shared folders"
bash "$REPO/hpcc/share_data.sh"

# The environments are built one after the other and each by itself: one that fails is
# named at the end and does not stop the others.
FAILED=()
step=1
for folder in "${FOLDERS[@]}"; do
    step=$((step + 1))
    echo
    echo "=== Step $step of $STEPS · $folder/hpcc/setup_env.sh: build the environment" \
        "of $folder"

    # In a subshell, so that the cd holds for this line only.
    if ! (cd "$REPO/$folder" && bash hpcc/setup_env.sh); then
        echo "=== $folder: its environment was NOT built. The other steps go on."
        FAILED+=("$folder")
    fi
done
echo
echo "=== Step $STEPS of $STEPS · data/get_wgisd.py: the public WGISD dataset, once" \
    "for the team"

# With the Python of the SAM 2.1 environment, in a subshell so that the settings of
# config.sh end here. A download that fails does not undo the setup.
(
    source "$REPO/sam2_pipeline/hpcc/config.sh"
    "$ENV_DIR/bin/python" "$REPO/data/get_wgisd.py"
) || echo "WGISD is not complete yet. To finish it later, in sam2_pipeline/ after" \
    "'source hpcc/activate.sh': python ../data/get_wgisd.py"
echo
if [ ${#FAILED[@]} -gt 0 ]; then
    echo "NOT built: the environment of ${FAILED[*]}. Every other step is done." >&2
    echo "The lines above each '=== Step' say what went wrong. To build one again," \
        "in its folder: bash hpcc/setup_env.sh" >&2
    exit 1
fi
echo "Done. SAM 3 and SAM 3.1 still need Meta's weights: run the two 'hf' lines each" \
    "of them printed above,"
echo "once, with a Hugging Face account that has been approved for facebook/sam3 and" \
    "facebook/sam3.1."
echo "To publish a round's results from here, log in to GitHub once: hpcc/README.md," \
    "step 1."
echo "Next: LABELLING.md"
