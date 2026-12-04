# Adding a model

A model is added when it has a row on the leaderboard, scored on the same labelled val clips and by the same rules as every other model. There are three ways to add one. Take the first that fits:

| The model | What it takes | Section |
|---|---|---|
| Weights that Ultralytics opens: another YOLO size or version, or YOLOE | One command, or one entry in the lineup file. No new folder. | [A model that Ultralytics opens](#a-model-that-ultralytics-opens) |
| A model in Python that runs with the packages of the SAM 2.1 environment | One Python class and one entry in the lineup file. | [A model as a Python class](#a-model-as-a-python-class) |
| Any other model | A folder and an environment of its own, as SAM 3 has. | [A model with a pipeline of its own](#a-model-with-a-pipeline-of-its-own) |

[The row's name](#the-rows-name) says how to name the model, whichever way it is added, so that the results page knows what it is.

A block that starts with `cd` is pasted into a terminal on the development node: log in, then `ssh dev-amd24-h200` ([`hpcc/README.md`](hpcc/README.md), "Log in"). It needs what steps 1 to 3 of that guide leave: the environments, and labelled clips marked done. Every other block holds lines for the file named above it.

## A model that Ultralytics opens

The SAM 2.1 environment holds Ultralytics, and the SAM 2.1 pipeline trains and scores these models.

**Fine-tuned on our clips.** Fetch the starting weights once, in the terminal, then train as a batch job. Put the weights' name in place of `yolo26s-seg.pt`, and in place of `yolo26s_grapes_v1` a name that ends with the name of the training round:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
source hpcc/activate.sh
python fruit.py download --yolo yolo26s-seg.pt
```

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
sbatch hpcc/run.sb train-detector --base yolo26s-seg.pt --name yolo26s_grapes_v1
```

The first block ends with `YOLO base weights ready: yolo26s-seg.pt`. The job writes `data/runs/yolo26s_grapes_v1/weights/best.pt`, and the leaderboard ([`sam2_pipeline/README.md`](sam2_pipeline/README.md#4-the-leaderboard), step 4) scores every such run without being told. It names the row after the starting weights and the run: `yolo26s-seg · pretrained → fine-tuned on our clips (yolo26s_grapes_v1)`. `--epochs`, `--imgsz` and `--batch` change the training (`python fruit.py train-detector --help`).

**Trained elsewhere, or asked by a text prompt.** The leaderboard scores such weights from an entry under `models:` in [`sam2_pipeline/configs/lineup.yaml`](sam2_pipeline/configs/lineup.yaml). A path is relative to `data/`, then to the repository:

```yaml
  - name: yolo26s · trained on WGISD
    type: ultralytics
    weights: runs/yolo26/wgisd_s1024/weights/best.pt
    conf: 0.25

  - name: yolo26s · trained on WGISD → SAM 2.1 base_plus pretrained
    type: detect_then_sam2
    size: base_plus
    detector: {type: ultralytics, weights: runs/yolo26/wgisd_s1024/weights/best.pt, conf: 0.25}
```

The first entry scores the weights alone, the second in front of SAM 2.1. `text: grape cluster` in an entry asks a YOLOE model by text. An entry whose weights are not on the computer is skipped, with a line that says so.

**In front of SAM 3, and on a whole video.** [`sam3_pipeline/README.md`](sam3_pipeline/README.md#4-yolo-finds-the-clusters-sam-3-follows-them), step 4, gives every detector of the leaderboard a row in front of SAM 3. On a video, the weights go to `--detector` of the SAM 2.1 pipeline ([`sam2_pipeline/README.md`](sam2_pipeline/README.md#5-count-the-clusters-in-a-video), step 5) or to `--model` of a YOLO pipeline ([`yolo26_pipeline/README.md`](yolo26_pipeline/README.md#4-fine-tune-on-our-own-clips), step 4).

## A model as a Python class

For a model whose code is Python and that runs with the packages of the SAM 2.1 environment. The leaderboard runs the class itself, on every val clip.

1. **The class.** Copy [`sam2_pipeline/examples/my_model.py`](sam2_pipeline/examples/my_model.py) to `sam2_pipeline/examples/newmodel.py` and fill in two methods. `prepare()` loads the weights. `predict(clip, prompts)` returns one array for the clip, frames × height × width, in which a pixel holds the number of its cluster and 0 where there is none; `clip.image(t)` is frame `t`. Set `tracks = True` when a cluster keeps its number from frame to frame.
2. **A package it needs.** A line in `sam2_pipeline/requirements.txt`, then `bash hpcc/setup_env.sh` in `sam2_pipeline/` ([`hpcc/README.md`](hpcc/README.md#the-environments), "The environments"). A model that needs another version of a package SAM 2.1 uses gets a pipeline of its own instead.
3. **The entry** under `models:` in `sam2_pipeline/configs/lineup.yaml`. The file's path is relative to the lineup file, and `args` are the arguments the class is made with:

   ```yaml
     - name: NewModel · pretrained
       type: python
       class: ../examples/newmodel.py:NewModel
       args: {threshold: 0.5}
   ```

The leaderboard then scores it with the others.

## A model with a pipeline of its own

The pattern is [`sam3_pipeline/`](sam3_pipeline/README.md): a folder and an environment of its own, and scripts that run the model there and leave what the shared tools read. The leaderboard never runs such a model: it scores the masks the model wrote. Nothing changes in another model's folder or environment. The steps add a model called NewModel in `newmodel_pipeline/`. Put the model's own name in place of `newmodel` and `NewModel` throughout, and give its scripts the names and commands of SAM 3's (`run.py clips`, `run.py video`, `finetune.py --run`): the lines of this guide then work as they are.

A model of a family that is here already takes less. `yolo11_pipeline/` is `yolo26_pipeline/` with other names, and `sam3_1_pipeline/` is `sam3_pipeline/`. Copy the files of the relative's folder that are in git (`git ls-files yolo26_pipeline` lists them; the weights and the logs beside them stay behind), change the names in `pipeline.py`, in the three files of `hpcc/`, in `requirements.txt` and in the READMEs, build the environment as in step 1, and go on at step 5. The model a YOLO folder ships also gets an entry in the lineup file, as `yolo26 · trained on WGISD` has.

### 1. The folder and the environment

```bash
cd ~/Capstone-MSU_Fruit
mkdir -p newmodel_pipeline/hpcc newmodel_pipeline/model
cp sam3_pipeline/hpcc/setup_env.sh sam3_pipeline/hpcc/activate.sh sam3_pipeline/hpcc/run.sb newmodel_pipeline/hpcc/
sed -i 's/SAM3_ENV_DIR/NEWMODEL_ENV_DIR/g; s/fruit_sam3/fruit_newmodel/g; s/sam3_pipeline/newmodel_pipeline/g; s/job-name=sam3/job-name=newmodel/; s/sam3-<job id>/newmodel-<job id>/' newmodel_pipeline/hpcc/setup_env.sh newmodel_pipeline/hpcc/activate.sh newmodel_pipeline/hpcc/run.sb
```

The three scripts now build and use `~/envs/fruit_newmodel`. The rest is written by hand:

| File | What goes in it |
|---|---|
| `requirements.txt` | The model's Python packages, each with what it is for. PyTorch is not among them: `hpcc/setup_env.sh` installs its CUDA 12.6 build first, and pip keeps that build for the packages that need it. |
| `hpcc/setup_env.sh` | Its check imports `sam3`: import the model's own package there. Its last lines print how to fetch Meta's weights: print how to fetch this model's, or fetch them there when that needs no login. Its comments still describe SAM 3. |
| `hpcc/run.sb` | What a job asks for when the `sbatch` line does not say: `--gpus`, `--mem` and `--time`. A job that asks for more than 4 hours waits much longer. |
| `run.py`, `finetune.py` | The model's code. It reads and writes in `data/` only ([`data/README.md`](data/README.md)); steps 2 to 4 say what the shared tools expect there. |
| `README.md`, `model/README.md` | Step 6. |

Then build the environment:

```bash
cd ~/Capstone-MSU_Fruit/newmodel_pipeline
bash hpcc/setup_env.sh
```

It ends with the line its check prints. From then on `source hpcc/activate.sh` in the folder gives a terminal the environment, and `sbatch hpcc/run.sb run.py clips` runs a script of the folder as a batch job, with its log in `newmodel-<job id>.out`. An environment with PyTorch takes 6 to 8 GB of the 100 GB a home folder holds (`quota`). `bash hpcc/setup.sh` builds one for every folder that has `hpcc/setup_env.sh`, so the new one is built with the others for whoever sets up after this.

### 2. The masks of the val clips

The leaderboard scores any folder `data/predictions/<name>/` that holds two things:

- **`<clip>/<frame>.png`** for every frame of every val clip, named like the frame in `data/dataset/JPEGImages/<clip>/`: `00000.png` for `00000.jpg`. The file is a greyscale PNG, 8-bit or 16-bit, of the frame's height and width. A pixel's value is the number of the cluster it belongs to, and 0 where there is none. A cluster keeps its number through the clip: the column *tracks found / true* counts the numbers of each clip, and every other score is taken frame by frame. The numbers need not start at 1, and a cluster of fewer than 100 pixels is not counted, in the labels or in the masks.
- **`recipe.json`**, in which `"row"` is the model's name on the leaderboard. Its other keys are free: the SAM 3 pipelines note the weights, the clips and the time there.

The val clips are the entries of `data/dataset/clips.json` with `"split": "val"` and `"status": "done"`. In `newmodel_pipeline/run.py` that is the lines below, with the model in place of `follow`, which gets the frames of one clip and returns one array of numbers for each:

```python
import json
import time
from pathlib import Path

import cv2
import numpy as np

DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "predictions" / "newmodel_release"
ROW = "NewModel · pretrained"

clips = json.loads((DATA / "dataset" / "clips.json").read_text())
val = [
    name
    for name, clip in clips.items()
    if clip.get("split") == "val" and clip.get("status") == "done"
]
for name in val:
    frames = sorted((DATA / "dataset" / "JPEGImages" / name).glob("*.jpg"))
    masks = follow(frames)
    (OUT / name).mkdir(parents=True, exist_ok=True)
    for frame, mask in zip(frames, masks):
        cv2.imwrite(str(OUT / name / f"{frame.stem}.png"), mask.astype(np.uint16))
recipe = {"row": ROW, "clips": val, "written": time.strftime("%Y-%m-%d %H:%M")}
(OUT / "recipe.json").write_text(json.dumps(recipe, indent=1))
```

`cmd_clips` and `write_recipe` in `sam3_pipeline/run.py` are the same for SAM 3.

**Score the folder alone first.** That takes seconds, where the whole leaderboard runs every model again. Save these lines as `newmodel_pipeline/lineup.yaml`, with the name that is in `recipe.json`:

```yaml
models:
  - name: NewModel · pretrained
    type: folder
    path: predictions/newmodel_release
    tracks: true
```

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
source hpcc/activate.sh
python fruit.py evaluate --lineup ../newmodel_pipeline/lineup.yaml --no-finetuned
```

It prints the leaderboard with the new row beside the rows that were there, and writes `data/results/compare_<clip>.mp4`: the labels and the model's masks side by side on the first val clip. A line that starts with `✗` in place of the row says what is wrong with the masks (the table at the end of this guide). The whole leaderboard needs no lineup entry: it finds the folder by its `recipe.json` ([`sam2_pipeline/README.md`](sam2_pipeline/README.md#4-the-leaderboard), step 4). It keeps a copy of the masks it scored in a folder named after the row.

### 3. Fine-tuning on our clips

A model is fine-tuned on the train clips only: the entries of `clips.json` with `"split": "train"` and `"status": "done"`. Their frames are in `data/dataset/JPEGImages/<clip>/` and their labels in `data/dataset/Annotations/<clip>/`, one PNG per frame in the form of step 2. Two converters are here to copy from: `export_coco` in `sam3_pipeline/finetune.py` writes the clips as a COCO dataset with one outline per cluster, and `python fruit.py export-yolo` in `sam2_pipeline/` writes them as a YOLO segmentation dataset.

Take the run's name as an argument, as `finetune.py --run grapes_v1` does: it is the name of the training round. Keep what the training writes in `data/runs/newmodel_grapes_v1/` and the fine-tuned model in the pipeline's `model/` folder. The masks of the fine-tuned model go in a folder of their own, `data/predictions/newmodel_grapes_v1/`, with the round in the row's name: `NewModel · pretrained → fine-tuned on our clips (grapes_v1)`.

### 4. The count of a whole video

A model that counts whole videos adds one line per video to `data/results/cluster_counts.csv`, the file every pipeline adds to. `python fruit.py counts` in `sam2_pipeline/` makes `cluster_counts_by_video.csv` from it: one row per video and one column per model, from the newest line of each.

| Column | What goes in it |
|---|---|
| `video` | The video's path under `data/videos/`, such as `2026/Grape--DJIOsmo/DJI_20010319022815_0391_D.MP4` |
| `model` | The name of the model's column: one per model and training round, such as `newmodel_grapes_v1` |
| `clusters` | The total |
| `seconds` | The seconds of video that were counted |
| `pipeline` | `newmodel` |
| `written` | The date and the time, such as `2026-12-03 21:05` |

`record_count` in `sam3_pipeline/run.py` writes such a line, and the header when the file is new. Give `run.py video` the two habits the other pipelines have: with a folder it counts every video in it, and it skips a video that has a line for this model, so that the count can be run again when new video arrives. Its overlay videos and per-frame counts go in `data/results/newmodel/`.

### 5. The two scripts that run every model

`hpcc/run_all.sh` fine-tunes and scores every model, and `hpcc/count_rows.sh` counts every video with every model. Both name each pipeline's jobs, so the new model's jobs are added by hand. They follow the SAM 3 jobs: submitted from the model's folder through its `hpcc/run.sb`, and left out with a line that says so when the environment is missing.

In `hpcc/run_all.sh`, above the line that starts with `J_EVAL=`. The three jobs are the ones SAM 3 has: the masks of the model as it was released, written again in every round so that they cover the val clips added since; the fine-tuning; and, once that has ended well, the masks of the fine-tuned model. `DEPS` holds the jobs the leaderboard waits for and `ALL` every job, for the line that cancels them:

```bash
env="$HOME/envs/fruit_newmodel"
if [ -x "$env/bin/python" ]; then
    J_NEW_RELEASE=$(submit "$REPO/newmodel_pipeline" hpcc/run.sb run.py clips \
        --checkpoint release)
    J_NEW=$(submit "$REPO/newmodel_pipeline" --time=04:00:00 hpcc/run.sb finetune.py \
        --run "$RUN")
    J_NEW_CLIPS=$(submit "$REPO/newmodel_pipeline" --dependency=afterok:$J_NEW \
        --kill-on-invalid-dep=yes hpcc/run.sb run.py clips)
    echo "jobs $J_NEW_RELEASE, $J_NEW, $J_NEW_CLIPS: NewModel  masks of the released" \
        "model, fine-tuning on our clips, then the masks of the fine-tuned model"
    DEPS="$DEPS:$J_NEW_RELEASE:$J_NEW_CLIPS"
    ALL="$ALL $J_NEW_RELEASE $J_NEW $J_NEW_CLIPS"
else
    echo "NewModel NOT submitted: no environment at $env" \
        "(newmodel_pipeline/hpcc/setup_env.sh)"
fi
```

In `hpcc/count_rows.sh`, above the line that starts with `J=$(submit "$REPO/sam2_pipeline" --dependency`:

```bash
env="$HOME/envs/fruit_newmodel"
if [ -x "$env/bin/python" ]; then
    J=$(submit "$REPO/newmodel_pipeline" --time=04:00:00 hpcc/run.sb run.py video \
        "$VIDEOS")
    echo "job $J: NewModel"
    DEPS="$DEPS:$J"
else
    echo "NewModel NOT submitted: no environment at $env" \
        "(newmodel_pipeline/hpcc/setup_env.sh)"
fi
```

Then check that both files are still shell scripts. Each line prints nothing when its file is:

```bash
cd ~/Capstone-MSU_Fruit
bash -n hpcc/run_all.sh
bash -n hpcc/count_rows.sh
```

### 6. The guides

The new folder gets a `README.md` with its steps as blocks to paste, which ends with the licence of the model and its weights, and a `model/README.md` that lists the models it ships, how each was trained and where to download it. `sam3_pipeline/` has both to start from. Weights stay out of git: `.gitignore` leaves out `*.pt`, `*.pth`, `*.ckpt` and `*.onnx`. Weights with another ending need a line there, and so does a small model that is to be in git, as the two YOLO models are. A fine-tuned model is shared on the release of its training round ([`sam3_pipeline/model/README.md`](sam3_pipeline/model/README.md)).

The other guides name every pipeline. SAM 3.1 is the pipeline that was added last, and this line lists each place in a guide or a shared script that names it:

```bash
cd ~/Capstone-MSU_Fruit
git grep -n "sam3_1" -- '*.md' '*.sh' ':!sam3_1_pipeline' ':!reproducibility/MSU_FRUIT_all_guides.md'
```

| Guide | Where the new model goes |
|---|---|
| [`README.md`](README.md) | A row in "The pipelines", a line in "Layout", a row in "Tests" when the folder has tests, and the model in "Tools" and in "Licence". |
| [`hpcc/README.md`](hpcc/README.md) | Step 4: the table of what each model starts from, "Ship a winner" and "Free the space". Step 5: "How it counts" and the list of folders. "Watch the jobs": the name of its logs. "One pipeline at a time". "What `setup.sh` does": the number of scripts, the table of steps, the environments in "What it leaves in your account" and the line that removes them. The folders are built in the order of their names, so the steps after the new one move down by one. "The environments": the first table. |
| [`data/README.md`](data/README.md) | "Folders": what it writes under `runs/` and `predictions/`. "Where the outputs are": its folder under `results/`, and where its fine-tuned model is. |
| [`reproducibility/README.md`](reproducibility/README.md) | A line in `GUIDES` of `reproducibility/build.py` puts the new README into the one-file guide. Name the pipeline in the two sentences of that folder's README that list the pipelines, then build the file again as it says. |

`results/` needs no change: its figures and tables take a model from the name of its row.

## The row's name

The results page reads what a model is from the name of its row ([`results/README.md`](results/README.md), "What the page shows"). These are the shapes it knows:

| The model | Its row |
|---|---|
| As it was released, asked by a text prompt | `NewModel · text 'grape cluster' · zero-shot` |
| As it was released, with no prompt | `NewModel · pretrained` |
| Trained on other data only | `NewModel · trained on WGISD` |
| Fine-tuned on our clips | `NewModel · text 'grape cluster' → fine-tuned on our clips (grapes_v1)`, or `NewModel · pretrained → fine-tuned on our clips (grapes_v1)` |
| A detector in front of it | `yolo26_grapes_v1 → NewModel · fine-tuned (grapes_v1)`, or `yolo26 → NewModel pretrained` |
| Shown each cluster once, by a box or a click | `NewModel · pretrained · box`, `NewModel · pretrained · click` |

- **The round** is the run name in the brackets, the one given to `hpcc/run_all.sh`. A model that is trained under a name of its own belongs to the round its name ends with: `yolo26s_grapes_v1` is in `grapes_v1`.
- **The part between the model's name and the arrow** has to be there: the model's name ends at the first ` · `. Without it the page shows `NewModel → fine-tuned on our clips (grapes_v1)` with that whole line as the model's name.
- **A name of another shape** is kept as it is and shown as a model that was not trained on our clips. `make_figures.py` and `make_tables.py` print such names when they run.

## If something goes wrong

| What you see | Do this |
|---|---|
| `✗ …: ValueError: … expected a PNG whose pixel values are object ids, got a RGB image` | The masks are colour images. Write one number per pixel: a greyscale PNG, 8-bit or 16-bit. |
| `✗ …: FileNotFoundError: … needs one PNG per frame, named like the frames` | A val clip has no masks, or not one for every frame. Write a file for every frame of every val clip, with nothing but 0 where the model finds no cluster. Masks that were written before a clip was marked done do not cover it: write them again. |
| `✗ …: AssertionError: … expected (…), got (…)` | The masks are not the size of the frames. The two brackets hold frames, height and width: what the clip has, then what the masks have. Bring the masks to the frame's size without blending numbers (nearest neighbour). |
| The folder has masks, and `scoring:` in the leaderboard's output does not list its row | The folder has no `recipe.json`. |
| A row under a name it should not have | The table keeps the rows of earlier runs. Correct `"row"` in `recipe.json`, or the entry's name in the lineup file, then start the table over: `sbatch hpcc/run.sb evaluate --fresh` in `sam2_pipeline/`, which scores every model again. |
| `skipping '…': … is not here` | The weights or the folder of a lineup entry are not on this computer. A path there is relative to `data/`, then to the repository. |
| `a name of another shape, kept as it is and without a round: …` from `make_figures.py` or `make_tables.py` | The row's name has none of the shapes of "The row's name". |
| `NewModel NOT submitted: no environment at …` from `hpcc/run_all.sh` or `hpcc/count_rows.sh` | In `newmodel_pipeline/`, on a development node: `bash hpcc/setup_env.sh`. Then run the script again. |
| `NOT built: the environment of newmodel_pipeline` at the end of `hpcc/setup.sh` | The lines under that folder's `=== Step` say why. Then, in that folder on a development node: `bash hpcc/setup_env.sh`. The other environments are ready. |
