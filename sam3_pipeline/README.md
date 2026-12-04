# SAM 3 pipeline

SAM 3 (Meta, November 2025) segments and tracks every object that matches a text prompt ("grape cluster"), with no boxes drawn by anyone. SAM 3.1 ([`../sam3_1_pipeline/`](../sam3_1_pipeline/README.md)) is the same model family with a faster multi-object tracker; this folder keeps the original so the two can be compared on the leaderboard. This folder counts the clusters in a video with it, scores it on our labelled clips next to every other model, and fine-tunes it on those clips.

```
../data/videos/<file>            ──▶ run.py video ──▶ ../data/results/sam3/<file>_sam3.mp4 + .csv, the total in ../data/results/cluster_counts.csv
../data/dataset (labelled clips) ──▶ run.py clips ──▶ ../data/predictions/sam3_text/ ──▶ the leaderboard in ../sam2_pipeline
../data/dataset (labelled clips) ──▶ finetune.py ──▶ model/sam3_<run>.pt ──▶ run.py clips ──▶ ../data/predictions/sam3_<run>/ ──▶ the leaderboard
../data/boxes/<detector>         ──▶ run.py clips --boxes ──▶ ../data/predictions/sam3_<run>_boxes_<detector>/ ──▶ the leaderboard
```

## On the MSU HPCC

Set up once: [`../hpcc/README.md`](../hpcc/README.md), step 1, which builds the environment and puts Meta's weights in `model/`. Every block below can be pasted as it is into a terminal on the development node: log in, then `ssh dev-amd24-h200`.

### 1. Count the clusters in a video

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline
source hpcc/activate.sh
python run.py video ../data/videos/2026/Grape--DJIOsmo/DJI_20010319022815_0391_D.MP4
```

A few minutes for a 20-second video. It ends with `Clusters counted: …`, writes `../data/results/sam3/<video>_sam3.mp4` (the video with every cluster tinted) and `.csv` (`frame`, `visible_now`, `clusters_so_far`), and adds the total to `../data/results/cluster_counts.csv`, the file every pipeline adds to. A total is the number of clusters the model followed, not a hand count, and not a yield estimate.

Every video of a folder, as a batch job (videos that have a total are skipped):

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline
sbatch --gpus=h200:1 --time=04:00:00 hpcc/run.sb run.py video ../data/videos/2026/Grape--DJIOsmo
```

The job asks for an H200: on a video the model used up to 40 GB of GPU memory on our rows, all that an A100 has. All 36 of our videos took about 1 hour 20 minutes.

### 2. Score the released model on our labelled clips

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline
source hpcc/activate.sh
python run.py clips --checkpoint release
```

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb evaluate
```

The first block writes the model's masks for the labelled val clips to `../data/predictions/sam3_text/`. The second is the leaderboard of every model, a few minutes in the terminal: this model is the row `SAM 3 · text 'grape cluster' · zero-shot`.

### 3. Fine-tune on our labelled clips

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline
sbatch --time=04:00:00 hpcc/run.sb finetune.py --run grapes_v1
```

One batch job: about 40 minutes for a few labelled clips, about 70 minutes for 30, about 2 hours 45 minutes for 80. It keeps about 10 GB in `../data/runs/sam3_grapes_v1/`, so look at `quota` first when your home folder is nearly full; [`../hpcc/README.md`](../hpcc/README.md#4-fine-tune-every-model-and-score-them-all), step 4, "Free the space", says when that folder can go. To see how far the job is (the first number in brackets is the epoch, 0 to 19):

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline
squeue --me
grep "Train Epoch" "$(ls -t sam3-*.out | head -1)" | tail -n 1
```

When `squeue --me` no longer lists the job, its log ends with `merged … detector tensors` and the model is `model/sam3_grapes_v1.pt`. Score it:

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline
source hpcc/activate.sh
python run.py clips
```

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb evaluate
```

Its row is `SAM 3 · text 'grape cluster' → fine-tuned on our clips (grapes_v1)`. From now on `run.py` uses the fine-tuned model, the newest file in `model/`, so step 1 counts with it; `--checkpoint release` after the command goes back to Meta's weights. A run name is trained once: after labelling more clips, use a new name such as `grapes_v2`.

After val clips have been added, the leaderboard needs the masks of an earlier round's model again, or it leaves that model out. They come from the same block with the model's file named: `python run.py clips --checkpoint model/sam3_grapes_v1.pt`.

### 4. YOLO finds the clusters, SAM 3 follows them

Here SAM 3 gets a detector's boxes in place of the text, the way the detector → SAM 2.1 rows work: the detector looks at every fourth frame, and SAM 3 outlines each cluster it finds and follows it. Every detector of the leaderboard gets its own row, so the rows show which YOLO works best in front of SAM 3. Only the tracker and the image encoder of the model work here: the part that fine-tuning trained to find clusters from the text is not used.

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
source hpcc/activate.sh
python fruit.py boxes
```

A minute or two. It runs every detector of the leaderboard (YOLO26, YOLO11 and YOLOE from `configs/lineup.yaml`, and every detector in `../data/runs/`) on the labelled val clips and writes their boxes to `../data/boxes/<detector>/`.

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline
source hpcc/activate.sh
python run.py clips --boxes all
```

A few minutes. It writes one folder of masks per detector, `../data/predictions/sam3_grapes_v1_boxes_<detector>/`, and ends with `Score them: …`.

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb evaluate
```

The new rows are `<detector> → SAM 3 · fine-tuned (grapes_v1)`, for example `yolo_grapes_v1 → SAM 3 · fine-tuned (grapes_v1)`; compare them with the detector → SAM 2.1 rows and with `SAM 3 · text 'grape cluster' → fine-tuned on our clips (grapes_v1)`. With `--checkpoint release` after `--boxes all` in the second block, the same with Meta's weights, rows `<detector> → SAM 3 pretrained`.

## Reference

### `run.py`

- **Weights**: the newest `.pt` in `model/` (Meta's release after the setup, a fine-tuned model after `finetune.py`). `--checkpoint release` forces Meta's weights, `--checkpoint <file>` a particular file.
- **Options**, before or after the command name: `--text "green grapes"` (one phrase per prompt), `--prob 0.4` (output threshold; default 0.5), `--data <folder>` (project folder; default `../data` or `$PROJECT_DIR`).
- **`video`**: the video goes through the model in stretches of 10 seconds that share one frame; a cluster keeps its id from one stretch to the next when its masks on the shared frame overlap. The total is the number of ids seen in at least two frames. `--start 60 --seconds 30` runs a stretch for a quick look; only a whole video adds its total. In a folder, `--overwrite` counts again the videos that have a total. A video's overlay and `.csv` are replaced by a later run with another model or prompt; each model's total stays in `cluster_counts.csv`.
- **`clips`**: each run writes `../data/predictions/<name>/` with a `recipe.json`, and the leaderboard adds a row for it by itself.
- **`clips --boxes`**: `all`, or folder names in `../data/boxes/` such as `--boxes yolo_grapes_v1 yolo26`. On each frame with boxes, a box on a cluster that is not followed yet is outlined and followed to the end of the clip; a box on one already followed is skipped (at most 200 clusters a clip). The boxes come from `python fruit.py boxes` in `../sam2_pipeline`, the environment with YOLO; after more val clips are marked done, run both again. SAM 3 only: SAM 3.1's tracker has another interface.

### `finetune.py`

It exports the labelled clips as a COCO dataset (`../data/runs/sam3_grapes_v1/dataset/`: train clips → `train/`, val clips → `test/`), runs Meta's trainer on it starting from the released weights (log, curves and checkpoint in `../data/runs/sam3_grapes_v1/`), and merges the fine-tuned detector into the released video checkpoint: `model/sam3_grapes_v1.pt` with a `.json` recipe. The trainer fine-tunes the detector, the part that finds clusters from the text; the tracker that follows them through the video stays as released. A job that runs out of time continues from its last finished epoch when the same line is submitted again. A training step whose numbers are not finite (NaN) changes no weights and is listed in `../data/runs/sam3_grapes_v1/logs/skipped_steps.txt`; the recipe counts these steps as `skipped_steps`.

| Argument | Default | Meaning |
|---|---|---|
| `--run` | required | Name of the run |
| `--epochs` | `20` | Training epochs; an epoch is one pass over the training images |
| `--epoch-size` | `100` | At least this many images per epoch; with fewer training images, each is shown several times |
| `--resolution` | `1008` | Input size; lower it if the GPU runs out of memory |
| `--batch` | `1` | Batch size |
| `--every` | `2` | Use every n-th frame of a clip |
| `--text` | `grape cluster` | The category name, which is the text prompt the model learns |
| `--dry-run` | | Export the dataset and write the recipe without training |
| `--merge-only <checkpoint>` | | No training: make the model from a trained `checkpoints/checkpoint.pt`, such as the last finished epoch of a run that stopped. The recipe records the epochs that checkpoint has |

With the defaults that is 2,000 training steps or more, about a second each on an A100 or H200. The fine-tuned file is 3 GB and ignored by git; share it through a GitHub Release ([model/README.md](model/README.md)).

### Files

| File | What it does |
|---|---|
| `run.py` | `video`: counts the clusters in a video, or in every video of a folder. `clips`: masks for the labelled val clips, from the text, or from a detector's boxes with `--boxes`. |
| `finetune.py` | Fine-tunes the model on our labelled clips with Meta's trainer and writes the result to `model/`. |
| `finetune.yaml` | Meta's fine-tuning recipe with our dataset and settings (filled in by `finetune.py`). |
| `meta_trainer.py` | Starts Meta's trainer for `finetune.py` with four corrections: the vision backbone can be trained, the presence loss has a slope everywhere, the gradient scale cannot shrink to nothing, and a training step whose numbers are not finite changes no weights. |
| `pipeline.py` | The names every script uses: model version, weights, data folder, where predictions and results go. |
| `model/` | The weights: Meta's release and our fine-tuned checkpoints ([model/README.md](model/README.md)). |
| `hpcc/` | On the HPCC: `activate.sh` for a terminal, `run.sb` for a batch job, `setup_env.sh` builds the environment. What each one does and how to change the environment: [`../hpcc/README.md`](../hpcc/README.md#the-environments). |
| `requirements.txt` | The environment's Python packages (Meta's `sam3` package with its trainer), with what each one is for. |

## On another computer

It needs an NVIDIA GPU with CUDA 12.6 or newer (not a CPU, not a Mac), Python 3.12 as `python3` (`python3 --version` says which it is), and access to the weights: request it at [facebook/sam3](https://huggingface.co/facebook/sam3) on Hugging Face and wait for the approval email. On a Linux machine. **Not on the HPCC**, where `hpcc/setup.sh` has built the environment already:

```bash
git clone --filter=blob:none https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit.git
cd Capstone-MSU_Fruit/sam3_pipeline
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
hf auth login
```

The last line asks for a token: make one at <https://huggingface.co/settings/tokens> and paste it. `cu126` is the CUDA 12.6 build of PyTorch; a newer card can need `cu128` in its place. Then, in the same terminal, the weights (3 to 4 GB):

```bash
hf download facebook/sam3 sam3.pt --local-dir model
```

The commands are then the ones above without the `source hpcc/activate.sh` and `sbatch` parts: `python run.py video` and the path of a video, `python run.py clips`, `python finetune.py --run grapes_v1`. In a new terminal, `source .venv/bin/activate` in this folder comes first.

- `run.py clips` and `finetune.py` need our labelled clips, which are not in git: copy `dataset/` from the team's shared folder on the HPCC, `/mnt/research/MSU-Fruit/dataset`, into the clone's `data/`.
- The leaderboard, `python fruit.py evaluate` in `../sam2_pipeline`, runs in that pipeline's own environment: [`../sam2_pipeline/INSTALL.md`](../sam2_pipeline/INSTALL.md).

## If something goes wrong

| What you see | Do this |
|---|---|
| `You are currently using a gateway node`, or `module(s) could not be loaded` | You are on a gateway node: `ssh dev-amd24-h200`, then paste the block again. |
| `can't open file …/run.py`, or `No module named 'sam3'` | Paste the whole block: it starts with the `cd` and `source hpcc/activate.sh` lines this folder needs. |
| `401` / `GatedRepoError` on download | Access to `facebook/sam3` not approved yet, or `hf auth login` not done on this machine. |
| `Killed` in the middle of a run in the terminal | The process used up the two hours of CPU time it gets on a development node. Submit the run as a batch job: `sbatch --time=04:00:00 hpcc/run.sb` and then the command without `python`. |
| `CUDA out of memory` | In the terminal, in a message that names another process with many GiB `in use`: that GPU of the development node is full of another person's program, and [`../hpcc/README.md`](../hpcc/README.md#one-pipeline-at-a-time), "One pipeline at a time", has the line that picks a free one. `run.py video` as a batch job: ask for an H200, `--gpus=h200:1` after `sbatch`, as in step 1. Else shorten `--seconds`. `finetune.py`: `--resolution 768`, or a bigger GPU. |
| `No module named sam3.train`, `psutil`, `einops`, `pycocotools` or `pkg_resources` | `python -m pip install -r requirements.txt`: it holds the `[train]` extra and the packages `sam3` imports without declaring them. |
| The fine-tuning job fails with `training stops` after `matrix contains invalid numeric entries` or `Loss is nan` | On more than 20 training steps the model's output or the loss was not finite, or the weights themselves are no longer finite; the line with `training stops` says which. The last finished epoch is saved: make the model from it with `python finetune.py --run grapes_v1 --merge-only ../data/runs/sam3_grapes_v1/checkpoints/checkpoint.pt`. |
| `No detector weights matched` after training | The trained checkpoint is kept in `../data/runs/sam3_<run>/checkpoints/`; open an issue with the first lines of `unmatched_tensors` from the `.json`. |
| Masks look right but the leaderboard shows 0 tracks | Check that `../data/dataset/clips.json` lists the clip as `val` and `done`. |

Licence: Meta's SAM License. The clips and videos belong to National Grape.
