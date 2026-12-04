# MSU FRUIT: HPCC instructions, labelling guide and pipeline guide
The guides on `main` of [Capstone-MSU_Fruit](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit) (commit `36af711`) as one file, in this order:

1. [HPCC instructions](#hpcc-instructions): the whole workflow on the MSU HPCC, from logging in to the cluster counts
2. [Labelling guide](#labelling-guide)
3. The pipelines, one at a time: [SAM 2.1](#sam-21-pipeline), [SAM 3](#sam-3-pipeline), [SAM 3.1](#sam-31-pipeline), [YOLO26](#yolo26-pipeline), [YOLO11](#yolo11-pipeline)
4. [How to add a model](#how-to-add-a-model): a new model on the leaderboard, beside these

A link from one of these guides to another jumps inside this file. Links to the guides that are not in it (`data/README.md`, the laptop `INSTALL.md` guides, the `model/` READMEs) open on GitHub.

---

## HPCC instructions

*From `hpcc/README.md`.*

Five steps. Every block can be pasted into a terminal as it is.

### Log in

Use your NetID in place of `netid`. Paste the two lines one at a time: `ssh` swallows whatever is pasted after it.

```bash
ssh netid@hpcc.msu.edu
```

```bash
ssh dev-amd24-h200
```

The first line lands on a gateway node, which runs no software and refuses `sbatch`. The second goes to a development node, where everything below is typed: the prompt then shows `dev-amd24-h200`.

### 1. Set up, once per person

```bash
git clone --filter=blob:none https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit.git ~/Capstone-MSU_Fruit
cd ~/Capstone-MSU_Fruit
bash hpcc/setup.sh
```

The first line copies this repository into your HPCC home folder; `--filter=blob:none` leaves the old versions of files on GitHub, which keeps the download small. `hpcc/setup.sh` then gets your HPCC account ready for the pipelines. It runs on the HPCC only: nothing is installed or changed on your own computer. It takes one to one and a half hours, prints each step as it starts, and ends with `Next: LABELLING.md`.

It does three things, in this order:

1. **Shared data.** `data/videos`, `data/dataset` and `data/wgisd` become links to the folders of the same names in `/mnt/research/MSU-Fruit`, so the team has one copy of the video, one set of clips and labels and one copy of the public WGISD dataset. Videos or clips already in the clone move there first. Everything else in `data/` stays in the clone: each person's own runs and results. You have to be a member of the `MSU-Fruit` research space: if you are not, the script stops here and nothing has been changed.
2. **One environment for each model**, and one for the results page, which also holds `gh`, GitHub's command line. An environment is a folder with its own Python and packages, apart from the HPCC's software and from the other environments, so a package that one model needs cannot break another model. SAM 2.1 comes first, `~/envs/fruit_sam2`: with it come Meta's SAM 2 code and the pretrained weights, in `~/.fruit_sam2`, and a Jupyter kernel, so that a notebook can run in this environment. Then `~/envs/fruit_results`, `~/envs/fruit_sam3_1`, `~/envs/fruit_sam3`, `~/envs/fruit_yolo11` and `~/envs/fruit_yolo26`. An environment that cannot be built does not stop the others: the script names it at the end.
3. **The public WGISD dataset.** The first time anyone on the team runs this, the photos are downloaded into the shared folder (420 MB); after that the step only checks them. It also copies the YOLO training photos into your clone (110 MB).

All of it takes about 40 GB of the 100 GB in your home folder. The script needs no administrator rights, changes no login file such as `~/.bashrc`, submits no jobs and asks no questions. [What `setup.sh` does](#what-setupsh-does) lists every folder it makes, where each download comes from and how to remove it all. [The environments](#the-environments) says what each environment file does and how to change it.

**Meta's weights for SAM 3 and SAM 3.1.** Request access at [facebook/sam3](https://huggingface.co/facebook/sam3) and [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) with one Hugging Face account and wait for the two approval emails. Then log in, once. It asks for a token: make one at <https://huggingface.co/settings/tokens> and paste it.

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline
source hpcc/activate.sh
hf auth login
```

Then download the two files, 3 to 4 GB each:

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline
source hpcc/activate.sh
hf download facebook/sam3 sam3.pt --local-dir model
hf download facebook/sam3.1 sam3.1_multiplex.pt --local-dir ../sam3_1_pipeline/model
```

**GitHub, to publish from the HPCC.** Only whoever publishes a round or sends a model to the team from the HPCC needs this; every other block of this guide runs without it. A round's results page, its leaderboard and its models go to GitHub from the HPCC itself, so that publishing a round needs no second computer ([`results/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/results/README.md), "After a new leaderboard"). For that the HPCC has to act on GitHub in your name, and you have to be a collaborator of the repository. Log in, once:

```bash
cd ~/Capstone-MSU_Fruit/results
source hpcc/activate.sh
GH_BROWSER=echo gh auth login --hostname github.com --git-protocol https --web
```

Answer *Authenticate Git with your GitHub credentials?* with Enter. It then shows a one-time code and waits for another Enter, which prints a web address: the HPCC has no browser to open, and `GH_BROWSER=echo` makes it print the address instead. Open the address in a browser on any device, sign in to GitHub and type the code. The terminal then says `Logged in as` and your GitHub name. The login is kept in `~/.config/gh` in your HPCC home folder until `gh auth logout`.

Then give git your name for the commits you make on the HPCC, once. The two lines take your name and your GitHub address for commits from your GitHub account:

```bash
cd ~/Capstone-MSU_Fruit/results
source hpcc/activate.sh
git config --global user.name "$(gh api user --jq '.name // .login')"
git config --global user.email "$(gh api user --jq '"\(.id)+\(.login)@users.noreply.github.com"')"
```

`python publish.py --check`, in the same folder, changes nothing and says whether the HPCC can publish for you.

Later, to get the team's latest code:

```bash
cd ~/Capstone-MSU_Fruit
git pull
```

After a pull that adds a model or an environment, `bash hpcc/setup.sh` builds the environments that are missing and keeps the others.

### 2. Bring in the video

Once for the team, and again when the partner sends new video: the video goes from SharePoint to the team's shared folder with Globus, then one block cuts it into clips. [`data/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/data/README.md#video-from-sharepoint), "Video from SharePoint", has the three steps and the block. When a teammate has done it, there is nothing to do here: your clone reads the same folder.

### 3. Label clips

In a Jupyter notebook on the HPCC you draw one box around each cluster, and SAM 2.1 outlines it and follows it through the clip: [`LABELLING.md`](#labelling-guide). The `val` clips come first, at least 8 from at least 2 videos, then as many `train` clips as you can. Labels made in Roboflow or CVAT come in with `fruit.py import-coco` / `import-yolo` ([`sam2_pipeline/README.md`](#labels-made-elsewhere), "Labels made elsewhere").

### 4. Fine-tune every model and score them all

Two things first:

- **Room in your home folder.** A round writes about 30 GB into your clone ("Free the space", below, has the table), and the home folder holds 100 GB. `quota` shows how full `home` is. A home folder that fills up while a round runs stops its trainings.
- **Labels that stand still.** Agree with the team that nobody marks a clip done, or changes a clip that is done, until the round's leaderboard is written. Each model trains on the clips that are done when its own job starts, and the leaderboard drops every row that was scored on other clips or labels.

```bash
quota
```

```bash
cd ~/Capstone-MSU_Fruit
bash hpcc/run_all.sh grapes_v1
```

It submits a chain of batch jobs, prints one line per job and returns at once. Run it once per name: while that name's jobs are queued or running, a second call stops and prints the line that cancels them. SAM 2.1 is two jobs: a job has 4 hours, and the second goes on where the first stopped if that was not enough. With the defaults the chain takes 4 to 8 hours once its jobs have started, most of it the SAM 2.1 training; [Watch the jobs](#watch-the-jobs) has the two lines that show where it stands. Every model learns from the labelled `train` clips. The last job scores all of them on the `val` clips, next to the models that were not fine-tuned: `data/results/leaderboard_val.csv`. Each row says what the model is: `· pretrained`, `· trained on WGISD`, `· zero-shot`, or `→ fine-tuned on our clips (<name>)`.

| Model | Starts from | Fine-tuned model |
|---|---|---|
| SAM 2.1 | Meta's pretrained `base_plus` | `data/models/sam2.1_base_plus_<name>.pt` |
| YOLO26 | `yolo26_pipeline/model/best.pt`, trained on WGISD | `data/runs/yolo26_<name>/weights/best.pt` |
| YOLO11 | `yolo11_pipeline/model/best.pt`, trained on WGISD | `data/runs/yolo11_<name>/weights/best.pt` |
| SAM 3 | Meta's release, also scored as released | `sam3_pipeline/model/sam3_<name>.pt` |
| SAM 3.1 | Meta's release, also scored as released | `sam3_1_pipeline/model/sam3_1_<name>.pt` |

A run name is trained once. After labelling more clips, use a new name, and give more steps and epochs if you want them (SAM 2.1 steps, YOLO epochs, SAM 3 epochs; the defaults are 3000, 100 and 20):

```bash
cd ~/Capstone-MSU_Fruit
bash hpcc/run_all.sh grapes_v2 5000 150 30
```

When `squeue --me` lists none of the jobs any more, see how each one ended:

```bash
cd ~/Capstone-MSU_Fruit
sacct -X -j "$(paste -sd, data/runs/run_all_grapes_v1.txt)" --format=JobID,JobName,State,Elapsed
```

Every job should say `COMPLETED`; the first SAM 2.1 job may say `TIMEOUT`, because the second one went on from there. `data/results/leaderboard_val.csv` is then the round's leaderboard. A job that says `FAILED` has the reason at the end of its log ([Watch the jobs](#watch-the-jobs)), and [If something goes wrong](#if-something-goes-wrong) has the cases met so far.

**Rows the chain does not make.** Two kinds:

- **A detector in front of SAM 3.** [`sam3_pipeline/README.md`](#4-yolo-finds-the-clusters-sam-3-follows-them), step 4: three blocks, one row per detector.
- **The SAM 3 and SAM 3.1 models of earlier rounds, once val clips have been added.** Their masks cover the val clips of their own round, and the leaderboard leaves out a model that has no masks for a val clip (`✗ … needs one PNG per frame`). To keep an earlier round in the table, write its masks again. For round `grapes_v1`, after the first block of that step 4, which makes the detectors' boxes:

  ```bash
  cd ~/Capstone-MSU_Fruit/sam3_pipeline
  source hpcc/activate.sh
  python run.py clips --checkpoint model/sam3_grapes_v1.pt
  python run.py clips --boxes all --checkpoint model/sam3_grapes_v1.pt
  ```

  ```bash
  cd ~/Capstone-MSU_Fruit/sam3_1_pipeline
  source hpcc/activate.sh
  python run.py clips --checkpoint model/sam3_1_grapes_v1.pt
  ```

  SAM 2.1 and the YOLO models of earlier rounds need nothing: the leaderboard runs them itself.

Then the leaderboard once more, so that every row is in it ([`sam2_pipeline/README.md`](#4-the-leaderboard), step 4). Three things follow.

**Write the round up.** [`results/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/results/README.md#after-a-new-leaderboard), "After a new leaderboard": two commands draw the figures and write the tables of the results page from the new leaderboard, and a third publishes the page and the leaderboard from the HPCC.

**Ship a winner.** Step 5 counts with the models in the `model/` folders.

- **SAM 3, SAM 3.1:** the fine-tuned model is in its pipeline's `model/` folder already, and `run.py` uses the newest file there.
- **SAM 2.1:** copy the fine-tuned `.pt` and its `.json` from `data/models/` into `sam2_pipeline/model/`.
- **YOLO26, YOLO11:** nothing to copy. `model/best.pt` stays the WGISD model: the leaderboard calls it `· trained on WGISD`, and the next round starts from it. A YOLO fine-tuned on our clips stays in `data/runs/` and counts a video when it is named, with `--model` in its own pipeline (step 4 of its README) or `--detector` in the SAM 2.1 pipeline (step 5 of its README).

Then fill in the table of that `model/` folder's README, which also has the block that puts a SAM model on the round's release for the team.

**Free the space.** What a round leaves in your clone:

| Where | What | Size |
|---|---|---|
| `data/runs/sam3_<name>/`, `data/runs/sam3_1_<name>/` | Meta's trainer for SAM 3 and SAM 3.1: its checkpoint, its logs and the copy of our clips it trained on | about 10 GB each |
| `sam3_pipeline/model/sam3_<name>.pt`, `sam3_1_pipeline/model/sam3_1_<name>.pt` | The fine-tuned SAM 3 and SAM 3.1 | 3.5 GB each |
| `data/runs/<name>/` | The SAM 2.1 training: its checkpoint and logs | about 1 GB |
| `data/models/sam2.1_base_plus_<name>.pt` | The fine-tuned SAM 2.1 | 0.3 GB |
| `data/runs/yolo26_<name>/`, `data/runs/yolo11_<name>/` | Each fine-tuned YOLO, with the copy of our clips it trained on | 0.4 GB each |

Once the round is scored, the two trainer folders can go. The models stay in the `model/` folders, each with its `.json` recipe:

```bash
cd ~/Capstone-MSU_Fruit
rm -rf data/runs/sam3_grapes_v1 data/runs/sam3_1_grapes_v1
```

That frees 20 GB. A training whose folder is gone cannot be continued or merged again.

### 5. Count the clusters in every video

```bash
cd ~/Capstone-MSU_Fruit
bash hpcc/count_rows.sh
```

It submits the batch jobs, prints one line per job and returns at once: one job per pipeline, each with 4 hours, and one that writes the table when they have ended. The SAM 3 and SAM 3.1 jobs ask for an H200, because on a video those models need as much GPU memory as an A100 has or more. Each of the two counted our 36 videos in under an hour and a half.

One folder under `data/videos`, or one video:

```bash
cd ~/Capstone-MSU_Fruit
bash hpcc/count_rows.sh 2026/Grape--DJIOsmo
```

One job per pipeline, each with the model it ships:

| Pipeline | How it counts |
|---|---|
| SAM 2.1 | YOLO26 finds the clusters, SAM 2.1 outlines and follows each one. A cluster keeps one id for as long as it is in view. |
| YOLO26, YOLO11 | Tracker ids (ByteTrack). An id counts once it has been followed for a second. |
| SAM 3, SAM 3.1 | The model's own ids, from the text prompt "grape cluster". |

The totals land in `data/results/`:

- `cluster_counts.csv`: one line per video and model.
- `cluster_counts_by_video.csv`: one row per video, one column per model.
- `sam2/`, `yolo26/`, `yolo11/`, `sam3/`, `sam3_1/`: each pipeline's overlay video and per-frame counts.

A video that has its total is skipped, so run the script again when new video arrives or a job ran out of time. A total is the number of clusters a model followed, not a hand count: count one row by hand and compare before relying on the numbers.

### Watch the jobs

```bash
squeue --me
```

`PD` is waiting, `R` is running, and a job that is no longer listed has finished. Jobs keep running when the terminal is closed or the connection drops. A job that asks for 4 hours or less usually starts within minutes. Stop one with `scancel` and its number from the first column.

The end of the newest log:

```bash
tail -n 20 "$(ls -t ~/Capstone-MSU_Fruit/*_pipeline/*.out | head -1)"
```

Each pipeline's logs are in its own folder, named `<job name>-<job id>.out`: `fruit-…` in `sam2_pipeline`, `sam3-…`, `sam3_1-…`, `yolo26-…`, `yolo11-…` in theirs.

How today's jobs ended:

```bash
sacct -X --format=JobID,JobName,State,Elapsed
```

`COMPLETED` is a job that did its work. `TIMEOUT` ran out of its hours and `FAILED` stopped on an error: in both cases the end of the job's log says where it was.

### One pipeline at a time

Each pipeline's README has its own steps as blocks to paste: [SAM 2.1](#sam-21-pipeline), [SAM 3](#sam-3-pipeline), [SAM 3.1](#sam-31-pipeline), [YOLO26](#yolo26-pipeline), [YOLO11](#yolo11-pipeline). They use two kinds of command:

- **In the terminal**, for what takes a few minutes: `source hpcc/activate.sh` in the pipeline's folder, then the command. A process on a development node gets two hours of CPU time; the activate scripts keep a program to 8 CPU threads so that this lasts.
- **As a batch job**, for training and for whole folders of video: `sbatch hpcc/run.sb …` from the pipeline's folder.

The development node's four GPUs are shared with everyone who is logged in, and a command in the terminal starts on the first one. When that one is full of another person's program, the command stops with `CUDA out of memory`. This line picks the GPU with the most free memory for every command that follows in the same terminal:

```bash
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -n 1 | cut -d, -f1)
```

A batch job gets a GPU of its own. Before an `sbatch` line in a terminal where the line above was used: `unset CUDA_VISIBLE_DEVICES`.

### Getting a better model

- **Labels decide everything.** More labelled clips from more videos (rows, light, cameras) beat more training steps on the same clips.
- **SAM 2.1:** start at 3000 steps; then `--lr`, `--encoder yes` (trains the image backbone too; needs a 40 GB GPU) and `--init` (continue from an earlier run). `python fruit.py train --help`.
- **YOLO on our clips:** `train-detector` trains at 1280 px for 100 epochs; next try `--epochs 200`, or a bigger base (`--base yolo26s-seg.pt`).
- **SAM 3 and SAM 3.1:** `finetune.py --epochs 40`, or `--resolution 768` if the GPU runs out of memory.
- **The video pipeline with both fine-tuned:** [`sam2_pipeline/README.md`](#sam-21-pipeline), step 5. To score that pair on the leaderboard, switch on its entry in `sam2_pipeline/configs/lineup.yaml`, the first one under "more you can switch on": delete the `# ` at the start of its four lines and put the run's name in place of `grapes_v1`. Then run the leaderboard again ([`sam2_pipeline/README.md`](#4-the-leaderboard), step 4).

### What `setup.sh` does

`hpcc/setup.sh` runs eight scripts, one after the other. Each script says in its comments what every step does. What to edit to change something is in "The environments" below.

| Step | Script | What it does |
|---|---|---|
| 1 | `hpcc/share_data.sh` | Makes `data/videos`, `data/dataset` and `data/wgisd` links to the team's shared folders. |
| 2 | `sam2_pipeline/hpcc/setup_env.sh` | Builds `~/envs/fruit_sam2`, fetches Meta's SAM 2 code and the pretrained weights, registers the Jupyter kernel, tests the GPU. |
| 3 | `results/hpcc/setup_env.sh` | Builds `~/envs/fruit_results`: matplotlib, for the figures and tables of the results page, and `gh`, which publishes them. |
| 4 | `sam3_1_pipeline/hpcc/setup_env.sh` | Builds `~/envs/fruit_sam3_1` and checks that Meta's `sam3` package loads. |
| 5 | `sam3_pipeline/hpcc/setup_env.sh` | The same for `~/envs/fruit_sam3`. |
| 6 | `yolo11_pipeline/hpcc/setup_env.sh` | Builds `~/envs/fruit_yolo11` and fetches Ultralytics' base weights into the pipeline's folder. |
| 7 | `yolo26_pipeline/hpcc/setup_env.sh` | The same for `~/envs/fruit_yolo26`. |
| 8 | `data/get_wgisd.py` | Fetches the public WGISD dataset into the shared folder when it is not complete there, checks every file, and copies the YOLO training photos into `data/wgisd_yolo/images/`. |

- **Steps 2 to 7 are every folder of the repository that has `hpcc/setup_env.sh`**: SAM 2.1 first, the others in the order of their names. A folder added later is built the same way ([`ADDING_A_MODEL.md`](#1-the-folder-and-the-environment), step 1).
- **Before step 1** the script checks that the HPCC's conda loads. When it does not, it stops there and nothing has been changed.
- **When step 1 fails**, the script stops.
- **When an environment cannot be built**, the script goes on with the others, names the one that failed in its last lines and ends without `Next: LABELLING.md`. That environment's `setup_env.sh` can be run again by itself.
- **A download that fails in step 8** can be finished later ([If something goes wrong](#if-something-goes-wrong)).

**What it leaves in your account**

| Where | What | Size |
|---|---|---|
| `~/envs/fruit_sam2`, `~/envs/fruit_sam3`, `~/envs/fruit_sam3_1`, `~/envs/fruit_yolo26`, `~/envs/fruit_yolo11` | The five models' environments: Python 3.12, PyTorch and each pipeline's packages. | 6 to 8 GB each, about 35 GB together |
| `~/envs/fruit_results` | The environment of the results page: Python 3.12, matplotlib and `gh`. | under 1 GB |
| `~/.fruit_sam2/` | Meta's SAM 2 code and the pretrained SAM 2.1, YOLOE and YOLO26 weights. | about 1 GB |
| `~/.local/share/jupyter/kernels/fruit_sam2/` | The Jupyter kernel "Python (fruit_sam2)". | a few small files |
| `~/.cache/pip` | pip's copy of what it downloaded. Safe to delete. | about 3 GB |
| `~/Capstone-MSU_Fruit/data/` | The links `videos`, `dataset` and `wgisd`, the YOLO training photos in `wgisd_yolo/images/`, and the empty folders `predictions/` and `models/`. | 110 MB |
| `~/Capstone-MSU_Fruit/yolo26_pipeline/`, `yolo11_pipeline/` | Ultralytics' base weights in two sizes: `yolo26n-seg.pt`, `yolo26s-seg.pt`, `yolo11n-seg.pt`, `yolo11s-seg.pt`. | about 60 MB |
| `/mnt/research/MSU-Fruit/wgisd` | The public WGISD dataset, in the team's shared folder: fetched by the first person who runs the setup. | 420 MB, once for the team |

conda, pip, Ultralytics and matplotlib also keep a few small settings and cache files under `~/.conda`, `~/.config` and `~/.cache`.

**Where the downloads come from**

| What | From |
|---|---|
| Python 3.12 and pip | conda-forge, through the HPCC's own conda (the Miniforge3 module) |
| PyTorch, the CUDA 12.6 build | `download.pytorch.org` |
| The other Python packages | PyPI. Each pipeline's `requirements.txt` lists them and says what they are for. |
| `gh`, GitHub's command line | conda-forge, like Python |
| Meta's SAM 2 code, Meta's `sam3` package, Ultralytics' CLIP | GitHub: `facebookresearch/sam2`, `facebookresearch/sam3`, `ultralytics/CLIP` |
| The pretrained SAM 2.1 weights | Meta's file server, `dl.fbaipublicfiles.com`. If it cannot be reached: the copy in Ultralytics' releases on GitHub. |
| The YOLOE, YOLO26 and YOLO11 weights | Ultralytics' releases on GitHub |
| The WGISD dataset | GitHub: `thsant/wgisd`, the files listed in `data/wgisd_files.sha256` |

**What it does not do**

- It installs nothing on your own computer. Everything above is in your HPCC account.
- It needs no administrator rights and asks no questions.
- It changes no login file such as `~/.bashrc`. The modules and the environment a script loads are gone again when that script ends.
- It submits no batch jobs and trains nothing.
- It does not log in to Hugging Face or to GitHub and does not download Meta's SAM 3 weights. Those are the blocks that follow it in step 1.
- In a fresh clone it moves and deletes nothing. Only when `data/videos`, `data/dataset` or `data/wgisd` already hold files does step 1 copy them to the shared folder and put the link in the folder's place. A file that the shared folder already has under the same name stays as it is there.

**Running it again** is safe: an environment that exists is kept and its packages are checked against the list, a file that is there is not downloaded again, a link that is right is left alone.

**Removing it.** Delete the folders of the first table: `rm -rf ~/envs/fruit_sam2 ~/envs/fruit_sam3 ~/envs/fruit_sam3_1 ~/envs/fruit_yolo26 ~/envs/fruit_yolo11 ~/envs/fruit_results ~/.fruit_sam2 ~/.local/share/jupyter/kernels/fruit_sam2`. Deleting `~/Capstone-MSU_Fruit` as well removes your clone, with the models and results of your own runs. The shared video, labels and WGISD photos in `/mnt/research/MSU-Fruit` stay.

### The environments

Each model runs in a conda environment of its own: a folder under `~/envs/` with its own Python and packages. Changing one model's packages changes no other model.

| Environment | Runs | Built by | Its packages |
|---|---|---|---|
| `~/envs/fruit_sam2` | SAM 2.1 with the YOLO detector in front of it, the labelling notebook and the leaderboard | `sam2_pipeline/hpcc/setup_env.sh` | `sam2_pipeline/requirements.txt` |
| `~/envs/fruit_sam3` | SAM 3 | `sam3_pipeline/hpcc/setup_env.sh` | `sam3_pipeline/requirements.txt` |
| `~/envs/fruit_sam3_1` | SAM 3.1 | `sam3_1_pipeline/hpcc/setup_env.sh` | `sam3_1_pipeline/requirements.txt` |
| `~/envs/fruit_yolo26` | YOLO26: training on WGISD, scoring, counting in video | `yolo26_pipeline/hpcc/setup_env.sh` | `yolo26_pipeline/requirements.txt` |
| `~/envs/fruit_yolo11` | YOLO11: the same | `yolo11_pipeline/hpcc/setup_env.sh` | `yolo11_pipeline/requirements.txt` |
| `~/envs/fruit_results` | The figures and tables of the results page, and publishing it | `results/hpcc/setup_env.sh` | `results/requirements.txt`, and `gh` |

- **The SAM 2.1 environment holds Ultralytics too.** Its pipeline is a YOLO detector in front of SAM 2.1, and its code is what reads our labels: `fruit.py train-detector` fine-tunes the YOLO models on our clips and `fruit.py evaluate` scores them, both in this environment.
- **Until its own environment has been built**, a YOLO pipeline or `results/` runs in the SAM 2.1 environment and prints a line that says so. `bash hpcc/setup.sh` builds what is missing.

Every folder with an environment has the same files, named here as they are inside that folder. Each says in its comments what its steps do. `results/` has no `run.sb`: its scripts take seconds.

| File | What it does | When it runs |
|---|---|---|
| `hpcc/setup_env.sh` | Builds the environment: makes the folder with Python 3.12, installs PyTorch, installs `requirements.txt`, checks that the packages load. | Once per person, by `hpcc/setup.sh` or by hand |
| `requirements.txt` | The list of Python packages, with what each one is for. | Read by `setup_env.sh` |
| `hpcc/activate.sh` | Switches a terminal to the environment, so that `python` is the environment's own. It lasts until the terminal is closed. | `source hpcc/activate.sh` at the top of a block |
| `hpcc/run.sb` | Does the same inside a batch job, then runs one command. | `sbatch hpcc/run.sb …` |
| `sam2_pipeline/hpcc/config.sh` | The SAM 2.1 pipeline's paths: the environment, the SAM 2 code and weights, the `data/` folder. | Read by the SAM 2.1 scripts, `hpcc/run_all.sh` and `hpcc/count_rows.sh` |
| `sam2_pipeline/environment.yml` | The SAM 2.1 environment for a laptop ([`INSTALL.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam2_pipeline/INSTALL.md)). The HPCC does not use it. | `conda env create` |

**Change an environment.** Edit the file, then run that pipeline's `setup_env.sh` again on a development node. It keeps what is there and installs what is new.

| To change | Edit | Then |
|---|---|---|
| A package: add one, or fix its version | The pipeline's `requirements.txt` | Run `setup_env.sh` again. A package taken off the list stays installed until it is uninstalled or the environment is built from scratch. |
| The version of Meta's `sam3` code | The `sam3[train]` line of `requirements.txt`: end it with `@` and a commit of Meta's repository. Leave it as it is to get Meta's newest code. | After `source hpcc/activate.sh`: `python -m pip uninstall -y sam3`. Then run `setup_env.sh` again. Without the uninstall, pip keeps the copy that is installed. |
| The version of Meta's SAM 2 code | `SAM2_COMMIT` in `sam2_pipeline/hpcc/setup_env.sh` and in `sam2_pipeline/fruit_sam2.py` | Delete `~/.fruit_sam2/sam2_repo`, then run `setup_env.sh` again. |
| The PyTorch or CUDA build | The `--index-url` line of `setup_env.sh`. `cu126` is the CUDA 12.6 build. | After `source hpcc/activate.sh`: `python -m pip uninstall -y torch torchvision`. Then run `setup_env.sh` again. |
| The Python version | `python=3.12` in `setup_env.sh` | Delete the environment's folder, then run `setup_env.sh` again. |
| Where the SAM 2.1 environment is kept | `ENV_DIR` in `sam2_pipeline/hpcc/config.sh` | Run `setup_env.sh` again, delete the old folder, and give the new path in the Jupyter form ([`LABELLING.md`](#labelling-guide), step 1). |
| Where another environment is kept | The default path in its `setup_env.sh`, `activate.sh` and `run.sb`, and where `hpcc/run_all.sh` and `hpcc/count_rows.sh` name it | Run `setup_env.sh` again, then delete the old folder. |
| An environment for a new model | The new folder's `requirements.txt` and `hpcc/setup_env.sh` ([`ADDING_A_MODEL.md`](#1-the-folder-and-the-environment), step 1) | `bash hpcc/setup.sh` finds the folder and builds its environment with the others. |
| The team's shared folder | The `SHARED` line of `hpcc/share_data.sh` | In each clone: remove the links `data/videos`, `data/dataset` and `data/wgisd`, then `bash hpcc/share_data.sh`. |
| An environment that no longer works | Nothing | Delete its folder, then run `setup_env.sh` again. |

### Adding a model

[`ADDING_A_MODEL.md`](#how-to-add-a-model) has the three ways to add one: weights that Ultralytics opens take one command, a model in Python takes one class, and any other model gets a folder and an environment of its own, as SAM 3 has, with no change in another model's.

### If something goes wrong

| What you see | Do this |
|---|---|
| `You are currently using a gateway node`, or `module(s) could not be loaded: "Miniforge3"` | You are on a gateway node. `ssh dev-amd24-h200`, then paste the block again. |
| `-bash: dev-amd24-h200: command not found` | It needs `ssh` in front: `ssh dev-amd24-h200`. |
| `Unable to open file hpcc/run.sb`, or `can't open file …/train.py` | The wrong folder. Every block starts with the `cd` line it needs; paste the whole block. |
| `Killed` in the middle of a run in the terminal | The process used up its two hours of CPU time. Start from `source hpcc/activate.sh` in the pipeline's folder, which limits the CPU threads, or submit the run as a batch job. |
| Several jobs of a round say `FAILED` in `sacct` after running for a while, a job after them fails in 0 seconds, and `quota` shows `home` at 100% or more | The home folder filled up and the trainings stopped while saving. Free space first ([step 4](#4-fine-tune-every-model-and-score-them-all), "Free the space": the trainer folders of earlier rounds). Then remove what the stopped trainings left, `rm -rf` with each one's folder from the table there: a checkpoint saved on a full disk may be incomplete, and a YOLO training that was cut off is not continued. Then `bash hpcc/run_all.sh` with the same name again. |
| `CUDA out of memory` in the terminal for a command that ran before, in a message that names another process with many GiB `in use` | Another person's program fills that GPU of the development node. [One pipeline at a time](#one-pipeline-at-a-time) has the line that picks the GPU with the most free memory. Then paste the block again. |
| `✗ …: FileNotFoundError: … needs one PNG per frame` in the leaderboard's output, and that model has no row | The model's masks do not cover every val clip: clips were marked done after the masks were written. [Step 4](#4-fine-tune-every-model-and-score-them-all), "Rows the chain does not make", writes them again. |
| `(… earlier row(s) were scored on a different set of clips or labels and were dropped)` | A val clip was marked done, or its labels changed, since those rows were scored, and rows scored on different clips are never shown together. The leaderboard scores every model again by itself. The SAM 3 and SAM 3.1 rows come back once their masks cover the new clips (the row above). |
| A detector's row is named `YOLO-seg → fine-tuned on our clips (…)`, or `python fruit.py boxes` lists it with fewer epochs than the 100 it was asked for | Its training was cut off, and a later job with the same name kept the unfinished `weights/best.pt`. Delete the run, `rm -rf data/runs/yolo26_grapes_v1`, and train it again from `sam2_pipeline/`: `sbatch --time=02:00:00 hpcc/run.sb train-detector --base ../yolo26_pipeline/model/best.pt --epochs 100 --name yolo26_grapes_v1`. |
| A job stays `PD` for a long time | Jobs that ask for more than 4 hours wait much longer. The scripts here ask for 4 hours or less; a job that runs out of time continues when it is submitted again. |
| `The HPCC's conda (the Miniforge3 module) does not load here` on a development node, or `conda` stops with `No module named …` before anything of ours runs | Check the cluster's own conda: `(module purge; module load Miniforge3; conda --version)`. If that fails too, it is the HPCC, not your setup: try later, or write to ICER through <https://contact.icer.msu.edu>. |
| `NOT built: the environment of …` at the end of the setup | The lines under that folder's `=== Step` say why. Then, in that folder on a development node: `bash hpcc/setup_env.sh`. The other environments are ready. |
| `No environment at … yet: the SAM 2.1 environment stands in` | Nothing is wrong: the run goes on in the SAM 2.1 environment. To give the folder its own, on a development node: `bash hpcc/setup.sh`. |
| `WGISD is not complete yet` at the end of the setup, or `No training photos in …` | On a development node, in `sam2_pipeline/` after `source hpcc/activate.sh`: `python ../data/get_wgisd.py`. It goes on where it stopped. |
| `401` or `GatedRepoError` from `hf download` | Access to that model is not approved yet, or `hf auth login` was not done (step 1). |
| After step 5 a video has no SAM 3.1 total in `cluster_counts_by_video.csv`, and the `sam3_1-…` log says `as many as --max-objects lets it` | The model reached the number of clusters it follows at once and left some out, so that video got no total. [`sam3_1_pipeline/README.md`](#sam-31-pipeline), "If something goes wrong", says how to count it. |
| `gh: command not found`, or `gh is not in this environment` | `gh` is in the results environment, which has not been built yet or was built before `gh` was part of it. On a development node, in `results/`: `bash hpcc/setup_env.sh`. |
| `Not ready to publish from this clone` | Each line under it names what is missing. The GitHub login and your name for commits are the two blocks of step 1. |
| `could not read Username for 'https://github.com'` from `git push` | git does not use your GitHub login. In `results/`, after `source hpcc/activate.sh`: `gh auth setup-git`. |

---

## Labelling guide

*From `LABELLING.md`.*

You draw one box around each grape cluster, once. SAM 2.1 turns the box into an outline and follows the cluster through the clip. You check every frame and fix what is wrong. Labelled clips are what every model is fine-tuned on and scored against.

### The rule

A cluster is what the vine carries when the video was shot: early in the season a flower cluster, a small bumpy green bunch on a young shoot; later a bunch of grapes.

1. One cluster, one box. Two clusters that touch are two if you can tell them apart. A cluster cut in two by a leaf, a shoot or a wire is one.
2. Label every cluster on the row in front of the camera, also the small and the half-hidden ones. Leave out the rows behind it.
3. A cluster keeps its outline and its number through the whole clip. If an outline jumps to another cluster, fix it.

### Open the labelling screen

On the MSU HPCC, after `bash hpcc/setup.sh` ([hpcc/README.md](#hpcc-instructions)) and with the video cut into clips ([data/README.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/data/README.md#video-from-sharepoint), "Video from SharePoint", step 3):

1. <https://ondemand.hpcc.msu.edu> ▸ *Interactive Apps* ▸ *Jupyter*. In the form: 3 hours (a session of under four hours starts much sooner), 4 cores, 16 GB of memory, Jupyter Lab ticked; Jupyter location *Conda Environment using Miniforge3 module*, with the environment `~/envs/fruit_sam2`; *Use GPUs* ticked, *Number of GPUs* 1, *GPU type* `h200`, `a100` or `l40s`. *Launch*, then *Connect* when the session is running. When its hours are up, start another: the labelling screen saves every change at once.
2. Open `Capstone-MSU_Fruit/sam2_pipeline/label.ipynb` and choose *Run ▸ Run All Cells*. There is nothing to set: it opens the clips in the clone's `data/` folder, which on the HPCC are the team's shared clips, and its first cell prints where they are. Under *2. What is left* it shows how many clips are still to do, drafted and done. The labelling screen opens under *4. Label*, on the first clip that is not done.

The notebook cuts no clips and moves none between `train` and `val`. A clip that is labelled changes only when you change it on the screen.

On a laptop the same notebook works on the clips in the clone's `data/dataset/` ([sam2_pipeline/INSTALL.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam2_pipeline/INSTALL.md)). In Colab, labelling is Step 3 of the pipeline notebook, `sam2_pipeline/notebooks/MSU_FRUIT_SAM2_pipeline.ipynb`.

### Label a clip

| To | Do this |
|---|---|
| Pick a clip | The **clip** menu: ⬜ to do, ✏️ draft, ✅ done. A name at the end means a teammate is on that clip: take another. |
| Label a cluster | Drag a box around it, on any frame. |
| Move through the clip | **◀ ▶** or the frame slider. A cluster that comes into view later: box it on that frame. |
| Fix a wrong outline | *a click will:* **Select**, click the cluster, press **Re-box selected**, drag the right box on that frame. |
| Nudge an outline | *a click will:* **Add to selected** or **Remove from selected**, then click the spot. |
| Remove a cluster | Select it, press **Delete selected**. |
| Take back the last change | **Undo**. |
| Finish the clip | Every cluster right in every frame: press **Clip checked: mark done**. |

Every change is saved at once. Only clips marked done are used. A clip marked done can still be opened and changed: change a `val` clip only to correct it, because after a change to one the next scoring drops every row of the leaderboard and scores all models again.

### How many

The `val` clips first (they are at the top of the menu): at least 8, from at least 2 videos. Every model is scored on them. Then as many `train` clips as you can.

How many clips are done, in a terminal on a development node ([hpcc/README.md](#hpcc-instructions), "Log in"):

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
source hpcc/activate.sh
python fruit.py status
```

### A head start

When a model already finds the clusters in this footage ([sam2_pipeline/README.md](#sam-21-pipeline), step 6, shows its boxes on them), let it draft the labels. In the notebook, under *3. Optional: a head start*, change `DRAFT = False` to `DRAFT = True` and run the cell: the model boxes the clusters in every clip that has no labels yet. Drafts and clips marked done stay as they are, and so does a clip that someone begins to label while the model is at work. Then open each drafted clip on the screen, add the clusters it missed, fix the wrong ones and mark it done.

Footage no model has learned, such as early-season video, has no head start at first. Label the val clips and a first batch of train clips by hand and fine-tune (next section). Then set `DETECTOR` in the same cell to the fine-tuned detector, `runs/yolo26_grapes_v1/weights/best.pt`, and let it draft the rest.

### Then

Fine-tune every model on the labelled clips and score them all ([hpcc/README.md](#hpcc-instructions), step 4):

```bash
cd ~/Capstone-MSU_Fruit
bash hpcc/run_all.sh grapes_v1
```

Labelling pauses while a round runs, until its leaderboard is written: each model trains on the clips that are done when its own job starts, and a `val` clip marked done in between drops the rows scored so far.

---

## SAM 2.1 pipeline

*From `sam2_pipeline/README.md`. "This folder" is `sam2_pipeline/`; paths such as `model/` and `../data/` start there.*

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam2_pipeline/notebooks/MSU_FRUIT_SAM2_pipeline.ipynb)

Label grape clusters in our video, fine-tune SAM 2.1 on the labels, score every model on the same held-out clips with the same rules, and count the clusters in a video.

```
videos ──▶ clips ──▶ labels ──▶ fine-tune ──▶ leaderboard ──▶ count the clusters in new video
```

On the MSU HPCC: the steps below. In Google Colab or on a laptop: [INSTALL.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam2_pipeline/INSTALL.md), with a 10-minute demo.

### In this folder

| File | What it is |
|---|---|
| `fruit.py` | The command line. Every step below is one of its commands: `status`, `clips`, `train`, `train-detector`, `evaluate`, `video`, `counts`, `check`, … (`python fruit.py --help`). |
| `fruit_sam2.py` | The code, in one file: clips and labels, SAM 2.1, the labelling screen, scoring, the leaderboard, training, counting. `fruit.py` and the notebooks call it. |
| `label.ipynb` | The labelling screen ([`../LABELLING.md`](#labelling-guide)). |
| `demo.ipynb` | 10-minute demo on public grapes: score pretrained SAM 2.1, fine-tune it, score again ([INSTALL.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam2_pipeline/INSTALL.md)). |
| `count_test.ipynb` | Our YOLO26 → SAM 2.1 counts against hand counts on 27 WGISD photos. |
| `notebooks/MSU_FRUIT_SAM2_pipeline.ipynb` | Every step in one notebook, for Google Colab. |
| `configs/lineup.yaml` | The models the leaderboard scores. Add any model here. |
| `examples/my_model.py` | Template for scoring a model of your own. |
| `model/` | The fine-tuned SAM 2.1 the team ships ([model/README.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam2_pipeline/model/README.md)). |
| `hpcc/` | On the HPCC: `activate.sh` for a terminal, `run.sb` for a job, `setup_env.sh` builds the environment, `config.sh` holds the paths ([`../hpcc/README.md`](#the-environments)). |
| `tests/` | `test_install.py`, a one-minute install check, and `test_labelling.py`, what the labelling tools may change (`python -m unittest discover -s tests`, seconds, no GPU). |
| `INSTALL.md`, `environment.yml` | Install guide and conda environment for a laptop. |
| `requirements.txt` | The Python packages of the HPCC environment, with what each one is for. |

**The project folder** is [`../data/`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/data/README.md): `videos/`, `dataset/` (clips and labels), `predictions/`, `models/`, `results/`, `runs/`. Every `fruit.py` command uses it unless you pass `--project`. In Colab it is on Google Drive; the demo keeps to `data/demo/`.

### On the MSU HPCC

Set up once: [`../hpcc/README.md`](#hpcc-instructions), step 1. Every block below can be pasted as it is into a terminal on a development node: log in, then `ssh dev-amd24-h200`.

#### 1. See what is in the project

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
source hpcc/activate.sh
python fruit.py status
```

It lists the videos, the clips cut from them, how many are labelled, the fine-tuned models and the last leaderboard.

#### 2. Cut new video into clips, then label

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
source hpcc/activate.sh
python fruit.py clips
```

It cuts 16-frame clips from every video under `data/videos/` that has none yet. Then label them: [`../LABELLING.md`](#labelling-guide).

#### 3. Fine-tune on the labelled clips

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
sbatch hpcc/run.sb train --run grapes_v1 --steps 3000
sbatch hpcc/run.sb train-detector --base ../yolo26_pipeline/model/best.pt --name yolo26_grapes_v1
```

Two batch jobs: SAM 2.1 from Meta's pretrained weights (→ `data/models/sam2.1_base_plus_grapes_v1.pt`) and the YOLO26 detector from its WGISD model (→ `data/runs/yolo26_grapes_v1/weights/best.pt`). `squeue --me` lists them until they are done; the logs are `fruit-<job id>.out` in this folder. A job has 4 hours, and 3000 steps on many clips can take longer: if the SAM 2.1 model is not there when its job has ended, submit the same line again and it goes on where it stopped. A run name is trained once: after labelling more clips, use a new name such as `grapes_v2`.

#### 4. The leaderboard

When `squeue --me` no longer lists the training jobs:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb evaluate
```

A few minutes in the terminal for a handful of models and clips. It scores every model on the labelled val clips, prints two tables and saves them as `data/results/leaderboard_val.csv`:

- **Prompted** (SAM 2.1): shown each cluster once by a box or a click, must follow it. Headline **J&F** (0–100).
- **Automatic** (YOLO26, YOLO11, YOLOE, detector → SAM 2.1, SAM 3, SAM 3.1, detector → SAM 3): gets only pixels. Headline **F1** at IoU 0.5, plus precision, recall, count error, tracks found vs true.

Row names say what each model is: `· pretrained`, `· trained on WGISD`, `· zero-shot`, or `→ fine-tuned on our clips (<run>)`. SAM 3 and SAM 3.1 get their rows from step 2 of their own READMEs, detector → SAM 3 from step 4 of the [SAM 3 README](#4-yolo-finds-the-clusters-sam-3-follows-them).

Every model is run again each time, so the time grows with the models and the val clips: the models of three training rounds on 33 val clips take a little over an hour. From about half an hour on, submit it as a batch job, which a closed terminal does not stop:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
sbatch hpcc/run.sb evaluate
```

When `squeue --me` no longer lists the job, the two tables are at the end of its log, the newest `fruit-….out` in this folder.

#### 5. Count the clusters in a video

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb video videos/2026/Grape--DJIOsmo/DJI_20010319022815_0391_D.MP4
```

A detector finds the clusters and SAM 2.1 outlines and follows each one, so a cluster keeps one id for as long as it is in view; the total is the number of ids. It writes `data/results/sam2/overlay_<video>_0s.mp4`, `.counts.csv` (per frame) and `.tracks.csv` (one row per cluster), and adds the total to `data/results/cluster_counts.csv`, the file every pipeline adds to.

With the two models fine-tuned in step 3:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb video videos/2026/Grape--DJIOsmo/DJI_20010319022815_0391_D.MP4 --detector runs/yolo26_grapes_v1/weights/best.pt --weights models/sam2.1_base_plus_grapes_v1.pt
```

Every video of a folder, as a batch job:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
sbatch hpcc/run.sb video videos/2026/Grape--DJIOsmo
```

Every model's total for every video:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
source hpcc/activate.sh
python fruit.py counts
```

| Option of `video` | Default | Meaning |
|---|---|---|
| `--detector` | `yolo26_pipeline/model/best.pt` | The detector: any YOLO weights (`runs/<name>/weights/best.pt` for one fine-tuned on our clips), or `yoloe-26m-seg.pt`, which looks for `--text` |
| `--weights` | newest in `model/`, else pretrained | SAM 2.1 weights |
| `--conf` | `0.25` | Keep boxes that score at least this |
| `--detector-imgsz` | `auto` | The detector's input size (next step) |
| `--start`, `--seconds` | the whole video | A stretch of it, e.g. `--seconds 20` for a quick look; only a whole video adds its total to the table |

#### 6. A model finds nothing in a video

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb check videos/2026/Grape--DJIOsmo/DJI_20010319022815_0391_D.MP4
```

It runs every detector on six frames of the video at every input size, prints a table (boxes per frame and top score), writes one picture per detector to `data/results/check/<video>/`, and says which detector and size to use, or that none works.

Three things make a detector silent:

| Cause | What `check` shows | Do this |
|---|---|---|
| The wrong weights: a base model such as `yolo26n-seg.pt`, which has no grape class, or a training run of an epoch or two | The weights line says so when the model loads | Use `yolo26_pipeline/model/best.pt` or a fine-tuned model |
| The wrong input size. A YOLO trained on photos only sees clusters about 40 to 100 px tall in the image it is given: footage shot closer needs a smaller size, wider shots a larger one | Boxes at some sizes, none at others | Nothing: the default size, `auto`, picks the size at which the detector is most sure |
| Footage unlike the photos the detector learned from, such as early-season video, where the clusters are flower clusters | No size has boxes, or a few low-scoring boxes sit on leaves | Label clips of this footage ([`../LABELLING.md`](#labelling-guide)) and fine-tune |

#### More about the jobs

`run.sb` asks for one A100 for 4 hours; override per job, for example `sbatch --gpus=v100:1 --time=02:00:00 hpcc/run.sb evaluate`. A training run that hits the time limit resumes when the same line is submitted again. Everything after `run.sb` goes to `fruit.py` (`python fruit.py --help` lists the commands); `bash --login hpcc/run.sb …` runs the same thing in the terminal instead of the queue. The project folder and the SAM 2.1 size are set in `hpcc/config.sh`.

### Reference

#### Reading the results

- Fine-tuning is not guaranteed to help. Compare fine-tuned and pretrained on the same val clips, and watch the comparison video before trusting a gap of a point or two.
- Labels drawn with SAM 2.1's help flatter its *box* rows; lean on the click rows and the automatic table.
- A cluster total is the number of clusters a model followed. A cluster that is hidden and comes back is counted twice, a missed one not at all. The leaderboard's *tracks found / true* column is that check on the labelled clips; count one row by hand before relying on a video's total.
- A cluster count is not yield; converting counts to kilograms needs a calibration against hand-harvested vines.

#### Scoring any model

The leaderboard scores every model in `configs/lineup.yaml` plus every model it finds in the project: SAM 2.1 weights in `model/` and `data/models/`, detectors from `train-detector` in `data/runs/`, SAM 3 and SAM 3.1 masks in `data/predictions/`. The table keeps the rows of earlier runs on the same clips, so models can be scored one at a time; `evaluate --fresh` starts it over.

To add a model, add an entry under `models:` in `configs/lineup.yaml`. Paths are relative to the project folder, then to the repository; an entry whose file is missing is skipped.

```yaml
  - {name: my YOLO-seg, type: ultralytics, weights: runs/yolo_detector/weights/best.pt}
  - {name: YOLO26 → SAM 2.1 fine-tuned, type: detect_then_sam2, checkpoint: sam2_pipeline/model/sam2.1_base_plus_grapes_v1.pt,
     detector: {type: ultralytics, weights: yolo26_pipeline/model/best.pt, conf: 0.25}}
  - {name: masks from another program, type: folder, path: predictions/my_masks, tracks: true}
  - {name: my model, type: python, class: ../examples/my_model.py:MyModel}
```

A `folder` entry is how a model that runs in another program is scored: one PNG per frame in `<path>/<clip>/`, named like the frames (`00000.png` for `00000.jpg`), with pixel value = cluster number (the same number for one cluster from frame to frame) and 0 = background. SAM 3 and SAM 3.1 write such folders.

[`../ADDING_A_MODEL.md`](#how-to-add-a-model) has the whole way for a new model, from its environment to its place in the guides.

#### Labels made elsewhere

Roboflow, CVAT, Label Studio or YOLO exports, with the path of your export in place of `export/…`:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
source hpcc/activate.sh
python fruit.py import-coco export/train/_annotations.coco.json
python fruit.py import-yolo export/train/images export/train/labels
python fruit.py approve --all-drafts
```

COCO or YOLO outlines are used as drawn. Box-only labels get a SAM 2.1 mask and stay drafts until checked in the labelling screen or approved with the third line. The split is by source video, read off the file names.

#### Words used here

| Word | Meaning |
|---|---|
| **clip** | 16 frames cut from a video, named after the video's path under `videos/`. Everything works on clips. |
| **label** | One mask per grape cluster per frame, drawn by SAM 2.1 from the box you draw. Stored in `data/dataset/Annotations/`. |
| **draft / done** | A clip's labels are a *draft* until you check them and press *Clip checked: mark done* (or run `fruit.py approve`). Only *done* clips are used for training and scoring. |
| **train / val** | Whole videos are held out as *val*. Models are fine-tuned on the train clips and scored on the val clips. |
| **pretrained** | SAM 2.1 as Meta released it. |
| **trained on WGISD** | A YOLO model trained on the public WGISD photos (the two YOLO pipelines). |
| **fine-tuned on our clips** | A model trained further on our labelled clips: `fruit.py train` for SAM 2.1 (from pretrained), `fruit.py train-detector` for YOLO (from the WGISD model). |
| **zero-shot** | No training: SAM 3, SAM 3.1 or YOLOE finding clusters from the text "grape cluster". |
| **prompted / automatic** | The two leaderboards: a model shown each cluster once (SAM 2.1, J&F score) vs a model that must find them itself (everything else, F1 score). |

### If something goes wrong

| What you see | Do this |
|---|---|
| `You are currently using a gateway node`, or `module(s) could not be loaded` | You are on a gateway node: `ssh dev-amd24-h200`, then paste the block again. |
| `conda: command not found`, `ModuleNotFoundError` | Paste the whole block: it starts with `source hpcc/activate.sh`, or runs through `hpcc/run.sb`. |
| `Unable to open file hpcc/run.sb`, or a job ends at once with an empty log | Submit from `sam2_pipeline/`: every block starts with the `cd` line. |
| `cannot find videos/…` | The path is under `data/videos/`: `python fruit.py status` lists every video with its path. |
| `Killed` in the middle of a run in the terminal | The process used up its two hours of CPU time on the development node. Submit the run as a batch job: the same line with `sbatch` in place of `bash --login`. |
| Job log: weights download fails | Compute nodes may be offline. On a development node: `python fruit.py download --sizes base_plus`. |
| `✗ …: FileNotFoundError: … needs one PNG per frame` in the leaderboard's output | That SAM 3 or SAM 3.1 model has no masks for a val clip that was marked done later. [`../hpcc/README.md`](#4-fine-tune-every-model-and-score-them-all), step 4, "Rows the chain does not make", writes them again. |
| `CUDA out of memory` while scoring | Smaller SAM 2.1 (`size:` in `configs/lineup.yaml`), or a bigger GPU than the A100 the job asks for (`sbatch --gpus=h200:1 …`). |
| `setup_env.sh` fails at `pip install torch` | Run it on a development node. If its final check fails on a GPU node, ask ICER which CUDA version the drivers support, `pip uninstall -y torch torchvision`, change `cu126` in the script, re-run. |
| Labelling screen blank in Colab | Runtime ▸ Restart session, Run all. In OnDemand, use JupyterLab. |
| Fine-tuned model scores worse | Fewer steps, or more labelled clips; check the labels the comparison video shows going wrong. |

Licences: SAM 2 code and weights Apache 2.0; Ultralytics YOLO/YOLOE AGPL-3.0; demo images WGISD, CC BY-NC 4.0.

---

## SAM 3 pipeline

*From `sam3_pipeline/README.md`. "This folder" is `sam3_pipeline/`; paths such as `model/` and `../data/` start there.*

SAM 3 (Meta, November 2025) segments and tracks every object that matches a text prompt ("grape cluster"), with no boxes drawn by anyone. SAM 3.1 ([`../sam3_1_pipeline/`](#sam-31-pipeline)) is the same model family with a faster multi-object tracker; this folder keeps the original so the two can be compared on the leaderboard. This folder counts the clusters in a video with it, scores it on our labelled clips next to every other model, and fine-tunes it on those clips. **MUST HAVE HUGGING FACE ACCESS TO THE GATED REPO TO RUN**

```
../data/videos/<file>            ──▶ run.py video ──▶ ../data/results/sam3/<file>_sam3.mp4 + .csv, the total in ../data/results/cluster_counts.csv
../data/dataset (labelled clips) ──▶ run.py clips ──▶ ../data/predictions/sam3_text/ ──▶ the leaderboard in ../sam2_pipeline
../data/dataset (labelled clips) ──▶ finetune.py ──▶ model/sam3_<run>.pt ──▶ run.py clips ──▶ ../data/predictions/sam3_<run>/ ──▶ the leaderboard
../data/boxes/<detector>         ──▶ run.py clips --boxes ──▶ ../data/predictions/sam3_<run>_boxes_<detector>/ ──▶ the leaderboard
```

### On the MSU HPCC

Set up once: [`../hpcc/README.md`](#hpcc-instructions), step 1, which builds the environment and puts Meta's weights in `model/`. Every block below can be pasted as it is into a terminal on the development node: log in, then `ssh dev-amd24-h200`.

#### 1. Count the clusters in a video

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

#### 2. Score the released model on our labelled clips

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

#### 3. Fine-tune on our labelled clips

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline
sbatch --time=04:00:00 hpcc/run.sb finetune.py --run grapes_v1
```

One batch job: about 40 minutes for a few labelled clips, about 70 minutes for 30, about 2 hours 45 minutes for 80. It keeps about 10 GB in `../data/runs/sam3_grapes_v1/`, so look at `quota` first when your home folder is nearly full; [`../hpcc/README.md`](#4-fine-tune-every-model-and-score-them-all), step 4, "Free the space", says when that folder can go. To see how far the job is (the first number in brackets is the epoch, 0 to 19):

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

#### 4. YOLO finds the clusters, SAM 3 follows them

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

### Reference

#### `run.py`

- **Weights**: the newest `.pt` in `model/` (Meta's release after the setup, a fine-tuned model after `finetune.py`). `--checkpoint release` forces Meta's weights, `--checkpoint <file>` a particular file.
- **Options**, before or after the command name: `--text "green grapes"` (one phrase per prompt), `--prob 0.4` (output threshold; default 0.5), `--data <folder>` (project folder; default `../data` or `$PROJECT_DIR`).
- **`video`**: the video goes through the model in stretches of 10 seconds that share one frame; a cluster keeps its id from one stretch to the next when its masks on the shared frame overlap. The total is the number of ids seen in at least two frames. `--start 60 --seconds 30` runs a stretch for a quick look; only a whole video adds its total. In a folder, `--overwrite` counts again the videos that have a total. A video's overlay and `.csv` are replaced by a later run with another model or prompt; each model's total stays in `cluster_counts.csv`.
- **`clips`**: each run writes `../data/predictions/<name>/` with a `recipe.json`, and the leaderboard adds a row for it by itself.
- **`clips --boxes`**: `all`, or folder names in `../data/boxes/` such as `--boxes yolo_grapes_v1 yolo26`. On each frame with boxes, a box on a cluster that is not followed yet is outlined and followed to the end of the clip; a box on one already followed is skipped (at most 200 clusters a clip). The boxes come from `python fruit.py boxes` in `../sam2_pipeline`, the environment with YOLO; after more val clips are marked done, run both again. SAM 3 only: SAM 3.1's tracker has another interface.

#### `finetune.py`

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

With the defaults that is 2,000 training steps or more, about a second each on an A100 or H200. The fine-tuned file is 3 GB and ignored by git; share it through a GitHub Release ([model/README.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam3_pipeline/model/README.md)).

#### Files

| File | What it does |
|---|---|
| `run.py` | `video`: counts the clusters in a video, or in every video of a folder. `clips`: masks for the labelled val clips, from the text, or from a detector's boxes with `--boxes`. |
| `finetune.py` | Fine-tunes the model on our labelled clips with Meta's trainer and writes the result to `model/`. |
| `finetune.yaml` | Meta's fine-tuning recipe with our dataset and settings (filled in by `finetune.py`). |
| `meta_trainer.py` | Starts Meta's trainer for `finetune.py` with four corrections: the vision backbone can be trained, the presence loss has a slope everywhere, the gradient scale cannot shrink to nothing, and a training step whose numbers are not finite changes no weights. |
| `pipeline.py` | The names every script uses: model version, weights, data folder, where predictions and results go. |
| `model/` | The weights: Meta's release and our fine-tuned checkpoints ([model/README.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam3_pipeline/model/README.md)). |
| `hpcc/` | On the HPCC: `activate.sh` for a terminal, `run.sb` for a batch job, `setup_env.sh` builds the environment. What each one does and how to change the environment: [`../hpcc/README.md`](#the-environments). |
| `requirements.txt` | The environment's Python packages (Meta's `sam3` package with its trainer), with what each one is for. |

### On another computer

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
- The leaderboard, `python fruit.py evaluate` in `../sam2_pipeline`, runs in that pipeline's own environment: [`../sam2_pipeline/INSTALL.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam2_pipeline/INSTALL.md).

### If something goes wrong

| What you see | Do this |
|---|---|
| `You are currently using a gateway node`, or `module(s) could not be loaded` | You are on a gateway node: `ssh dev-amd24-h200`, then paste the block again. |
| `can't open file …/run.py`, or `No module named 'sam3'` | Paste the whole block: it starts with the `cd` and `source hpcc/activate.sh` lines this folder needs. |
| `401` / `GatedRepoError` on download | Access to `facebook/sam3` not approved yet, or `hf auth login` not done on this machine. |
| `Killed` in the middle of a run in the terminal | The process used up the two hours of CPU time it gets on a development node. Submit the run as a batch job: `sbatch --time=04:00:00 hpcc/run.sb` and then the command without `python`. |
| `CUDA out of memory` | In the terminal, in a message that names another process with many GiB `in use`: that GPU of the development node is full of another person's program, and [`../hpcc/README.md`](#one-pipeline-at-a-time), "One pipeline at a time", has the line that picks a free one. `run.py video` as a batch job: ask for an H200, `--gpus=h200:1` after `sbatch`, as in step 1. Else shorten `--seconds`. `finetune.py`: `--resolution 768`, or a bigger GPU. |
| `No module named sam3.train`, `psutil`, `einops`, `pycocotools` or `pkg_resources` | `python -m pip install -r requirements.txt`: it holds the `[train]` extra and the packages `sam3` imports without declaring them. |
| The fine-tuning job fails with `training stops` after `matrix contains invalid numeric entries` or `Loss is nan` | On more than 20 training steps the model's output or the loss was not finite, or the weights themselves are no longer finite; the line with `training stops` says which. The last finished epoch is saved: make the model from it with `python finetune.py --run grapes_v1 --merge-only ../data/runs/sam3_grapes_v1/checkpoints/checkpoint.pt`. |
| `No detector weights matched` after training | The trained checkpoint is kept in `../data/runs/sam3_<run>/checkpoints/`; open an issue with the first lines of `unmatched_tensors` from the `.json`. |
| Masks look right but the leaderboard shows 0 tracks | Check that `../data/dataset/clips.json` lists the clip as `val` and `done`. |

Licence: Meta's SAM License. The clips and videos belong to National Grape.

---

## SAM 3.1 pipeline

*From `sam3_1_pipeline/README.md`. "This folder" is `sam3_1_pipeline/`; paths such as `model/` and `../data/` start there.*

SAM 3.1 (Meta, March 2026) segments and tracks every object that matches a text prompt ("grape cluster"), with no boxes drawn by anyone. It is SAM 3 with Object Multiplex, a faster tracker for many objects at once; the original SAM 3 is [`../sam3_pipeline/`](#sam-3-pipeline). This folder counts the clusters in a video with it, scores it on our labelled clips next to every other model, and fine-tunes it on those clips. **MUST HAVE HUGGING FACE ACCESS TO THE GATED REPO TO RUN**

```
../data/videos/<file>            ──▶ run.py video ──▶ ../data/results/sam3_1/<file>_sam3_1.mp4 + .csv, the total in ../data/results/cluster_counts.csv
../data/dataset (labelled clips) ──▶ run.py clips ──▶ ../data/predictions/sam3_1_text/ ──▶ the leaderboard in ../sam2_pipeline
../data/dataset (labelled clips) ──▶ finetune.py ──▶ model/sam3_1_<run>.pt ──▶ run.py clips ──▶ ../data/predictions/sam3_1_<run>/ ──▶ the leaderboard
```

### On the MSU HPCC

Set up once: [`../hpcc/README.md`](#hpcc-instructions), step 1, which builds the environment and puts Meta's weights in `model/`. Every block below can be pasted as it is into a terminal on the development node: log in, then `ssh dev-amd24-h200`.

#### 1. Count the clusters in a video

```bash
cd ~/Capstone-MSU_Fruit/sam3_1_pipeline
source hpcc/activate.sh
python run.py video ../data/videos/2026/Grape--DJIOsmo/DJI_20010319022815_0391_D.MP4
```

A few minutes for a 20-second video. It ends with `Clusters counted: …`, writes `../data/results/sam3_1/<video>_sam3_1.mp4` (the video with every cluster tinted) and `.csv` (`frame`, `visible_now`, `clusters_so_far`), and adds the total to `../data/results/cluster_counts.csv`, the file every pipeline adds to. A total is the number of clusters the model followed, not a hand count, and not a yield estimate.

Every video of a folder, as a batch job (videos that have a total are skipped):

```bash
cd ~/Capstone-MSU_Fruit/sam3_1_pipeline
sbatch --gpus=h200:1 --time=04:00:00 hpcc/run.sb run.py video ../data/videos/2026/Grape--DJIOsmo
```

The job asks for an H200: on a video the model used up to 72 GB of GPU memory on our rows, more than an A100 (40 GB) has. All 36 of our videos took about 1 hour 15 minutes.

#### 2. Score the released model on our labelled clips

```bash
cd ~/Capstone-MSU_Fruit/sam3_1_pipeline
source hpcc/activate.sh
python run.py clips --checkpoint release
```

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb evaluate
```

The first block writes the model's masks for the labelled val clips to `../data/predictions/sam3_1_text/`. The second is the leaderboard of every model, a few minutes in the terminal: this model is the row `SAM 3.1 · text 'grape cluster' · zero-shot`.

#### 3. Fine-tune on our labelled clips

```bash
cd ~/Capstone-MSU_Fruit/sam3_1_pipeline
sbatch --time=04:00:00 hpcc/run.sb finetune.py --run grapes_v1
```

One batch job: about 40 minutes for a few labelled clips, about 70 minutes for 30, about 2 hours 45 minutes for 80. It keeps about 10 GB in `../data/runs/sam3_1_grapes_v1/`, so look at `quota` first when your home folder is nearly full; [`../hpcc/README.md`](#4-fine-tune-every-model-and-score-them-all), step 4, "Free the space", says when that folder can go. To see how far the job is (the first number in brackets is the epoch, 0 to 19):

```bash
cd ~/Capstone-MSU_Fruit/sam3_1_pipeline
squeue --me
grep "Train Epoch" "$(ls -t sam3_1-*.out | head -1)" | tail -n 1
```

When `squeue --me` no longer lists the job, its log ends with `merged … detector tensors` and the model is `model/sam3_1_grapes_v1.pt`. Score it:

```bash
cd ~/Capstone-MSU_Fruit/sam3_1_pipeline
source hpcc/activate.sh
python run.py clips
```

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb evaluate
```

Its row is `SAM 3.1 · text 'grape cluster' → fine-tuned on our clips (grapes_v1)`. From now on `run.py` uses the fine-tuned model, the newest file in `model/`, so step 1 counts with it; `--checkpoint release` after the command goes back to Meta's weights. A run name is trained once: after labelling more clips, use a new name such as `grapes_v2`.

After val clips have been added, the leaderboard needs the masks of an earlier round's model again, or it leaves that model out. They come from the same block with the model's file named: `python run.py clips --checkpoint model/sam3_1_grapes_v1.pt`.

### Reference

#### `run.py`

- **Weights**: the newest `.pt` in `model/` (Meta's release after the setup, a fine-tuned model after `finetune.py`). `--checkpoint release` forces Meta's weights, `--checkpoint <file>` a particular file.
- **Options**, before or after the command name: `--text "green grapes"` (one phrase per prompt), `--prob 0.4` (output threshold; default 0.5), `--max-objects 512` (how many objects it follows at once; default 64 on the clips and 256 on a video, where every 64 take about 1 GB of the job's memory), `--data <folder>` (project folder; default `../data` or `$PROJECT_DIR`).
- **`video`**: the video goes through the model in stretches of 10 seconds that share one frame; a cluster keeps its id from one stretch to the next when its masks on the shared frame overlap. The total is the number of ids seen in at least two frames. `--start 60 --seconds 30` runs a stretch for a quick look; only a whole video adds its total. A video on which the model reached the limit of `--max-objects` left clusters out: the run says so at its end and adds no total. On a video, the clusters that come into view later are followed as a group of their own, as SAM 3 follows them; the clips keep Meta's setting for SAM 3.1 (`build_predictor` in `run.py` says why). In a folder, `--overwrite` counts again the videos that have a total. A video's overlay and `.csv` are replaced by a later run with another model or prompt; each model's total stays in `cluster_counts.csv`.
- **`clips`**: each run writes `../data/predictions/<name>/` with a `recipe.json`, and the leaderboard adds a row for it by itself.

#### `finetune.py`

It exports the labelled clips as a COCO dataset (`../data/runs/sam3_1_grapes_v1/dataset/`: train clips → `train/`, val clips → `test/`), runs Meta's trainer on it starting from the released weights (log, curves and checkpoint in `../data/runs/sam3_1_grapes_v1/`), and merges the fine-tuned detector into the released video checkpoint: `model/sam3_1_grapes_v1.pt` with a `.json` recipe. The trainer fine-tunes the detector, the part that finds clusters from the text; the tracker that follows them through the video stays as released. A job that runs out of time continues from its last finished epoch when the same line is submitted again. A training step whose numbers are not finite (NaN) changes no weights and is listed in `../data/runs/sam3_1_grapes_v1/logs/skipped_steps.txt`; the recipe counts these steps as `skipped_steps`.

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

With the defaults that is 2,000 training steps or more, about a second each on an A100 or H200. The fine-tuned file is 3 GB and ignored by git; share it through a GitHub Release ([model/README.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam3_1_pipeline/model/README.md)).

#### Files

| File | What it does |
|---|---|
| `run.py` | `video`: counts the clusters in a video, or in every video of a folder. `clips`: masks for the labelled val clips. |
| `finetune.py` | Fine-tunes the model on our labelled clips with Meta's trainer and writes the result to `model/`. |
| `finetune.yaml` | Meta's fine-tuning recipe with our dataset and settings (filled in by `finetune.py`). |
| `meta_trainer.py` | Starts Meta's trainer for `finetune.py` with four corrections: the vision backbone can be trained, the presence loss has a slope everywhere, the gradient scale cannot shrink to nothing, and a training step whose numbers are not finite changes no weights. |
| `pipeline.py` | The names every script uses: model version, weights, data folder, where predictions and results go. |
| `model/` | The weights: Meta's release and our fine-tuned checkpoints ([model/README.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam3_1_pipeline/model/README.md)). |
| `hpcc/` | On the HPCC: `activate.sh` for a terminal, `run.sb` for a batch job, `setup_env.sh` builds the environment. What each one does and how to change the environment: [`../hpcc/README.md`](#the-environments). |
| `requirements.txt` | The environment's Python packages (Meta's `sam3` package with its trainer), with what each one is for. |

### On another computer

It needs an NVIDIA GPU with CUDA 12.6 or newer (not a CPU, not a Mac), Python 3.12 as `python3` (`python3 --version` says which it is), and access to the weights: request it at [facebook/sam3.1](https://huggingface.co/facebook/sam3.1) on Hugging Face and wait for the approval email. On a Linux machine. **Not on the HPCC**, where `hpcc/setup.sh` has built the environment already:

```bash
git clone --filter=blob:none https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit.git
cd Capstone-MSU_Fruit/sam3_1_pipeline
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
hf auth login
```

The last line asks for a token: make one at <https://huggingface.co/settings/tokens> and paste it. `cu126` is the CUDA 12.6 build of PyTorch; a newer card can need `cu128` in its place. Then, in the same terminal, the weights (3 to 4 GB):

```bash
hf download facebook/sam3.1 sam3.1_multiplex.pt --local-dir model
```

The commands are then the ones above without the `source hpcc/activate.sh` and `sbatch` parts: `python run.py video` and the path of a video, `python run.py clips`, `python finetune.py --run grapes_v1`. In a new terminal, `source .venv/bin/activate` in this folder comes first.

- `run.py clips` and `finetune.py` need our labelled clips, which are not in git: copy `dataset/` from the team's shared folder on the HPCC, `/mnt/research/MSU-Fruit/dataset`, into the clone's `data/`.
- The leaderboard, `python fruit.py evaluate` in `../sam2_pipeline`, runs in that pipeline's own environment: [`../sam2_pipeline/INSTALL.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam2_pipeline/INSTALL.md).

### If something goes wrong

| What you see | Do this |
|---|---|
| `You are currently using a gateway node`, or `module(s) could not be loaded` | You are on a gateway node: `ssh dev-amd24-h200`, then paste the block again. |
| `can't open file …/run.py`, or `No module named 'sam3'` | Paste the whole block: it starts with the `cd` and `source hpcc/activate.sh` lines this folder needs. |
| `401` / `GatedRepoError` on download | Access to `facebook/sam3.1` not approved yet, or `hf auth login` not done on this machine. |
| `Killed` in the middle of a run in the terminal | The process used up the two hours of CPU time it gets on a development node. Submit the run as a batch job: `sbatch --time=04:00:00 hpcc/run.sb` and then the command without `python`. |
| `the model was following 256 objects, as many as --max-objects lets it, and left new ones out` at the end of a video | The count of that video is too low, so it has no total. Run the same command again with a higher limit at its end, `--max-objects 512`: in a folder, only the videos without a total are counted. |
| `CUDA out of memory` | In the terminal, in a message that names another process with many GiB `in use`: that GPU of the development node is full of another person's program, and [`../hpcc/README.md`](#one-pipeline-at-a-time), "One pipeline at a time", has the line that picks a free one. `run.py video` as a batch job: ask for an H200, `--gpus=h200:1` after `sbatch`, as in step 1. Else lower `--max-objects` or shorten `--seconds`. `finetune.py`: `--resolution 768`, or a bigger GPU. |
| `No module named sam3.train`, `psutil`, `einops`, `pycocotools` or `pkg_resources` | `python -m pip install -r requirements.txt`: it holds the `[train]` extra and the packages `sam3` imports without declaring them. |
| The fine-tuning job fails with `training stops` after `matrix contains invalid numeric entries` or `Loss is nan` | On more than 20 training steps the model's output or the loss was not finite, or the weights themselves are no longer finite; the line with `training stops` says which. The last finished epoch is saved: make the model from it with `python finetune.py --run grapes_v1 --merge-only ../data/runs/sam3_1_grapes_v1/checkpoints/checkpoint.pt`. |
| `No detector weights matched` after training | The trained checkpoint is kept in `../data/runs/sam3_1_<run>/checkpoints/`; open an issue with the first lines of `unmatched_tensors` from the `.json`. |
| Masks look right but the leaderboard shows 0 tracks | Check that `../data/dataset/clips.json` lists the clip as `val` and `done`. |

Licence: Meta's SAM License. The clips and videos belong to National Grape.

---

## YOLO26 pipeline

*From `yolo26_pipeline/README.md`. "This folder" is `yolo26_pipeline/`; paths such as `model/` and `../data/` start there.*

YOLO26n-seg finds and outlines grape clusters in a photo or a video frame. This folder trains it, scores it and counts the clusters in a video with it. It reads everything from `../data/` and writes training runs to `../data/runs/yolo26/` and everything else to `../data/results/yolo26/`. The model it ships is `model/best.pt`.

```
../data/wgisd_yolo ──▶ train.py ──▶ ../data/runs/yolo26/<run>/weights/best.pt ──▶ model/best.pt ──▶ evaluate.py · count_test.py · video.py
```

On a laptop: [INSTALL.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/yolo26_pipeline/INSTALL.md).

### On the MSU HPCC

Set up once: [`../hpcc/README.md`](#hpcc-instructions), step 1. It builds this folder's environment, `~/envs/fruit_yolo26`. Every block below can be pasted as it is into a terminal on a development node: log in, then `ssh dev-amd24-h200`.

#### 1. Score the shipped model

```bash
cd ~/Capstone-MSU_Fruit/yolo26_pipeline
source hpcc/activate.sh
python evaluate.py
python count_test.py
```

About a minute each. `evaluate.py` prints box and mask mAP on the 27 held-out WGISD test photos. `count_test.py` compares cluster counts with hand counts on the same photos and writes `../data/results/yolo26/count_test.csv` and the annotated photos in `../data/results/yolo26/count_test/`. These are scores on WGISD photos; the leaderboard of the SAM 2.1 pipeline scores this model on our own labelled clips.

#### 2. Count the clusters in a video

```bash
cd ~/Capstone-MSU_Fruit/yolo26_pipeline
source hpcc/activate.sh
python video.py --video ../data/videos/2026/Grape--DJIOsmo/DJI_20010319022815_0391_D.MP4
```

Every cluster gets an id that follows it from frame to frame (ByteTrack). The total is the number of ids followed for at least a second. It writes `../data/results/yolo26/<video>_track.mp4` (masks, boxes, ids, the count so far) and `<video>_track.csv`, and adds the total to `../data/results/cluster_counts.csv`, the file every pipeline adds to. A total is the number of clusters the tracker followed, not a hand count, and not a yield estimate.

Every video of a folder, as a batch job (videos that have a total are skipped):

```bash
cd ~/Capstone-MSU_Fruit/yolo26_pipeline
sbatch hpcc/run.sb video.py --video-dir ../data/videos/2026/Grape--DJIOsmo
```

#### 3. Train on WGISD

```bash
cd ~/Capstone-MSU_Fruit/yolo26_pipeline
source hpcc/activate.sh
python ../data/get_wgisd.py
python train.py
```

Ten minutes or less: 50 epochs on the public WGISD photos. It ends with `Best weights: …` and the path of the run folder under `../data/runs/yolo26/`, which also holds `results.csv`, the curves and the confusion matrix. The training photos are not in git: the `get_wgisd.py` line fetches them, and does nothing when they are there already ([`../data/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/data/README.md)).

A stronger model (bigger network, larger images, more epochs), as a batch job, once the photos are there:

```bash
cd ~/Capstone-MSU_Fruit/yolo26_pipeline
sbatch hpcc/run.sb train.py --model yolo26s-seg.pt --imgsz 1024 --batch 8 --epochs 150 --name wgisd_s1024
```

When `squeue --me` no longer lists it, score that run:

```bash
cd ~/Capstone-MSU_Fruit/yolo26_pipeline
source hpcc/activate.sh
python evaluate.py --model ../data/runs/yolo26/wgisd_s1024/weights/best.pt
```

To ship a run, copy its `weights/best.pt` over `model/best.pt` and update [model/README.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/yolo26_pipeline/model/README.md).

#### 4. Fine-tune on our own clips

The labels live in the SAM 2.1 pipeline, so this is one of its jobs. It starts from the shipped model:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
sbatch hpcc/run.sb train-detector --base ../yolo26_pipeline/model/best.pt --name yolo26_grapes_v1
```

When `squeue --me` no longer lists it, the leaderboard scores it next to every other model:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb evaluate
```

Count a video with it:

```bash
cd ~/Capstone-MSU_Fruit/yolo26_pipeline
source hpcc/activate.sh
python video.py --video ../data/videos/2026/Grape--DJIOsmo/DJI_20010319022815_0391_D.MP4 --model ../data/runs/yolo26_grapes_v1/weights/best.pt
```

### Reference

#### `train.py`

| Argument | Default | Meaning |
| --- | --- | --- |
| `--data` | `../data/wgisd_yolo/grape.yaml` | Dataset ([`../data/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/data/README.md)) |
| `--model` | `yolo26n-seg.pt` | Starting weights: an Ultralytics name (downloaded) or a file such as `model/best.pt` |
| `--epochs` | `50` | Epochs (stops early after 20 without improvement) |
| `--imgsz` | `512` | Image size |
| `--batch` | `2` | Batch size; raise it on a GPU with more than 4 GB |
| `--name` | `wgisd` | Run folder `../data/runs/yolo26/<name>/`; a number is added when it exists |
| `--device` | `auto` | `auto`, `cpu`, or a CUDA device such as `0` |

#### `evaluate.py` and `count_test.py`

`evaluate.py`: `--model <weights>` scores another checkpoint, `--split val` the validation split; several `--model` weights write a side-by-side table to `../data/results/yolo26/evaluate_<split>.csv`; the plots are in `../data/runs/yolo26/eval_test_<name>/`. `count_test.py`: `--conf` (default 0.25) trades missed clusters for false ones. Both score a model at the image size it was trained at.

#### `video.py`

| Argument | Default | Meaning |
| --- | --- | --- |
| `--video` / `--video-dir` | one required | One video, or every video under a folder at any depth (subfolders kept in the output; unreadable and still-syncing files skipped; videos that have a total skipped unless `--overwrite`) |
| `--model` | `model/best.pt` | Weights |
| `--conf` | `0.30` | Minimum confidence |
| `--imgsz` | `auto` | The size a frame is shrunk to before the model sees it. `auto` tries every size on five frames of the video, prints what it finds at each and uses the one at which the model is most sure; a number fixes it |
| `--max-frames`, `--start-sec` | the whole video | With `--video`: a stretch of it, e.g. `--max-frames 300` for a quick look. Only a whole video adds its total to the table; a folder is always counted whole |
| `--mode` | `track` | `detect` draws what is in each frame, without ids or a total |
| `--output` | `../data/results/yolo26/<video>_<mode>.mp4` | Output video; the CSV gets the same name. A folder's videos go to `../data/results/yolo26/<folder>/` |

The input size matters because a model trained on photos only sees clusters of about the size they had in those photos: this one, about 40 to 100 px tall in the image it is given. Footage shot closer needs a smaller size, wider shots a larger one.

#### Files

| File | What it does |
|---|---|
| `train.py` | Trains the model: on the public WGISD photos by default, on our own labels with `--data`. |
| `evaluate.py` | Box and mask mAP on the WGISD test photos; several weights make a table. |
| `count_test.py` | Cluster counts against hand counts on the 27 WGISD test photos. |
| `video.py` | Counts the clusters in a video, or in every video of a folder: annotated video, per-frame counts, the total. |
| `pipeline.py` | The names every script uses (the model file, the data folder, where runs and results go) and `load()`, which opens a weights file and says what it is. |
| `model/` | The model this pipeline ships ([model/README.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/yolo26_pipeline/model/README.md)). |
| `hpcc/` | On the HPCC: `activate.sh` for a terminal, `run.sb` for a batch job, `setup_env.sh` builds the environment. What each one does and how to change the environment: [`../hpcc/README.md`](#the-environments). |
| `tests/` | `python -m unittest discover -s tests` |
| `requirements.txt` | Python packages, with what each one is for. |

The model detects grape clusters, not berries. Outside the HPCC, fine-tuning on our own labels is two commands: `python fruit.py export-yolo` in `../sam2_pipeline/` writes `../data/yolo_dataset/`, then `python train.py --data ../data/yolo_dataset/data.yaml --model model/best.pt --imgsz 1280 --name vineyard` here. Labels made in Roboflow work the same way: export them as a YOLO segmentation dataset and point `--data` at its `data.yaml`.

### If something goes wrong

| What you see | Do this |
| --- | --- |
| `You are currently using a gateway node`, or `module(s) could not be loaded` | You are on a gateway node: `ssh dev-amd24-h200`, then paste the block again. |
| `can't open file …/train.py`, or `No module named 'ultralytics'` | Paste the whole block: it starts with the `cd` and `source hpcc/activate.sh` lines this folder needs. |
| `Killed` in the middle of a run in the terminal | The process used up the two hours of CPU time it gets on a development node. Submit the run as a batch job: `sbatch hpcc/run.sb` and then the command without `python`. |
| A job log says a download failed | Fetch the base weights once on the development node: `source hpcc/activate.sh`, then `python -c "from ultralytics import YOLO; YOLO('yolo26s-seg.pt')"` in this folder, and submit again. |
| `Missing weights: …/model/best.pt` | Incomplete clone (`git status`), or train a model (step 3) and copy it there. |
| `Missing …/wgisd_yolo/grape.yaml` | `python ../data/wgisd_yolo/prepare_wgisd.py` |
| `No training photos in …`, or `No photos in …` | `python ../data/get_wgisd.py` on a development node or on your own computer, then run the command again. |
| CUDA out of memory | Lower `--batch` (training) or `--imgsz` (video). |
| CUDA unavailable | The CPU is used. For a GPU, install a CUDA build of PyTorch (INSTALL.md). |
| `… is a base model` | A base model such as `yolo26n-seg.pt` has no grape class. Use `model/best.pt` or a trained run. |
| `No clusters found` | The table printed at the start shows what the model saw at every input size. Nothing at any size, or false positives and missed clusters: the model has only seen WGISD photos, so label our footage ([`../LABELLING.md`](#labelling-guide)) and fine-tune (step 4). |

Licences: [WGISD](https://github.com/thsant/wgisd) CC BY-NC 4.0, [Ultralytics](https://github.com/ultralytics/ultralytics) AGPL-3.0. Repository: [`../LICENSE.txt`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/LICENSE.txt).

---

## YOLO11 pipeline

*From `yolo11_pipeline/README.md`. "This folder" is `yolo11_pipeline/`; paths such as `model/` and `../data/` start there.*

YOLO11n-seg finds and outlines grape clusters in a photo or a video frame; it is the model the team shipped in October. This folder trains it, scores it and counts the clusters in a video with it. It reads everything from `../data/` and writes training runs to `../data/runs/yolo11/` and everything else to `../data/results/yolo11/`. The model it ships is `model/best.pt`.

```
../data/wgisd_yolo ──▶ train.py ──▶ ../data/runs/yolo11/<run>/weights/best.pt ──▶ model/best.pt ──▶ evaluate.py · count_test.py · video.py
```

On a laptop: [INSTALL.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/yolo11_pipeline/INSTALL.md).

### On the MSU HPCC

Set up once: [`../hpcc/README.md`](#hpcc-instructions), step 1. It builds this folder's environment, `~/envs/fruit_yolo11`. Every block below can be pasted as it is into a terminal on a development node: log in, then `ssh dev-amd24-h200`.

#### 1. Score the shipped model

```bash
cd ~/Capstone-MSU_Fruit/yolo11_pipeline
source hpcc/activate.sh
python evaluate.py
python count_test.py
```

About a minute each. `evaluate.py` prints box and mask mAP on the 27 held-out WGISD test photos. `count_test.py` compares cluster counts with hand counts on the same photos and writes `../data/results/yolo11/count_test.csv` and the annotated photos in `../data/results/yolo11/count_test/`. These are scores on WGISD photos; the leaderboard of the SAM 2.1 pipeline scores this model on our own labelled clips.

#### 2. Count the clusters in a video

```bash
cd ~/Capstone-MSU_Fruit/yolo11_pipeline
source hpcc/activate.sh
python video.py --video ../data/videos/2026/Grape--DJIOsmo/DJI_20010319022815_0391_D.MP4
```

Every cluster gets an id that follows it from frame to frame (ByteTrack). The total is the number of ids followed for at least a second. It writes `../data/results/yolo11/<video>_track.mp4` (masks, boxes, ids, the count so far) and `<video>_track.csv`, and adds the total to `../data/results/cluster_counts.csv`, the file every pipeline adds to. A total is the number of clusters the tracker followed, not a hand count, and not a yield estimate.

Every video of a folder, as a batch job (videos that have a total are skipped):

```bash
cd ~/Capstone-MSU_Fruit/yolo11_pipeline
sbatch hpcc/run.sb video.py --video-dir ../data/videos/2026/Grape--DJIOsmo
```

#### 3. Train on WGISD

```bash
cd ~/Capstone-MSU_Fruit/yolo11_pipeline
source hpcc/activate.sh
python ../data/get_wgisd.py
python train.py
```

Ten minutes or less: 50 epochs on the public WGISD photos. It ends with `Best weights: …` and the path of the run folder under `../data/runs/yolo11/`, which also holds `results.csv`, the curves and the confusion matrix. The training photos are not in git: the `get_wgisd.py` line fetches them, and does nothing when they are there already ([`../data/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/data/README.md)).

A stronger model (bigger network, larger images, more epochs), as a batch job, once the photos are there:

```bash
cd ~/Capstone-MSU_Fruit/yolo11_pipeline
sbatch hpcc/run.sb train.py --model yolo11s-seg.pt --imgsz 1024 --batch 8 --epochs 150 --name wgisd_s1024
```

When `squeue --me` no longer lists it, score that run:

```bash
cd ~/Capstone-MSU_Fruit/yolo11_pipeline
source hpcc/activate.sh
python evaluate.py --model ../data/runs/yolo11/wgisd_s1024/weights/best.pt
```

To ship a run, copy its `weights/best.pt` over `model/best.pt` and update [model/README.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/yolo11_pipeline/model/README.md).

#### 4. Fine-tune on our own clips

The labels live in the SAM 2.1 pipeline, so this is one of its jobs. It starts from the shipped model:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
sbatch hpcc/run.sb train-detector --base ../yolo11_pipeline/model/best.pt --name yolo11_grapes_v1
```

When `squeue --me` no longer lists it, the leaderboard scores it next to every other model:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
bash --login hpcc/run.sb evaluate
```

Count a video with it:

```bash
cd ~/Capstone-MSU_Fruit/yolo11_pipeline
source hpcc/activate.sh
python video.py --video ../data/videos/2026/Grape--DJIOsmo/DJI_20010319022815_0391_D.MP4 --model ../data/runs/yolo11_grapes_v1/weights/best.pt
```

### Reference

#### `train.py`

| Argument | Default | Meaning |
| --- | --- | --- |
| `--data` | `../data/wgisd_yolo/grape.yaml` | Dataset ([`../data/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/data/README.md)) |
| `--model` | `yolo11n-seg.pt` | Starting weights: an Ultralytics name (downloaded) or a file such as `model/best.pt` |
| `--epochs` | `50` | Epochs (stops early after 20 without improvement) |
| `--imgsz` | `512` | Image size |
| `--batch` | `2` | Batch size; raise it on a GPU with more than 4 GB |
| `--name` | `wgisd` | Run folder `../data/runs/yolo11/<name>/`; a number is added when it exists |
| `--device` | `auto` | `auto`, `cpu`, or a CUDA device such as `0` |

#### `evaluate.py` and `count_test.py`

`evaluate.py`: `--model <weights>` scores another checkpoint, `--split val` the validation split; several `--model` weights write a side-by-side table to `../data/results/yolo11/evaluate_<split>.csv`; the plots are in `../data/runs/yolo11/eval_test_<name>/`. `count_test.py`: `--conf` (default 0.25) trades missed clusters for false ones. Both score a model at the image size it was trained at.

#### `video.py`

| Argument | Default | Meaning |
| --- | --- | --- |
| `--video` / `--video-dir` | one required | One video, or every video under a folder at any depth (subfolders kept in the output; unreadable and still-syncing files skipped; videos that have a total skipped unless `--overwrite`) |
| `--model` | `model/best.pt` | Weights |
| `--conf` | `0.30` | Minimum confidence |
| `--imgsz` | `auto` | The size a frame is shrunk to before the model sees it. `auto` tries every size on five frames of the video, prints what it finds at each and uses the one at which the model is most sure; a number fixes it |
| `--max-frames`, `--start-sec` | the whole video | With `--video`: a stretch of it, e.g. `--max-frames 300` for a quick look. Only a whole video adds its total to the table; a folder is always counted whole |
| `--mode` | `track` | `detect` draws what is in each frame, without ids or a total |
| `--output` | `../data/results/yolo11/<video>_<mode>.mp4` | Output video; the CSV gets the same name. A folder's videos go to `../data/results/yolo11/<folder>/` |

The input size matters because a model trained on photos only sees clusters of about the size they had in those photos: this one, about 40 to 100 px tall in the image it is given. Footage shot closer needs a smaller size, wider shots a larger one.

#### Files

| File | What it does |
|---|---|
| `train.py` | Trains the model: on the public WGISD photos by default, on our own labels with `--data`. |
| `evaluate.py` | Box and mask mAP on the WGISD test photos; several weights make a table. |
| `count_test.py` | Cluster counts against hand counts on the 27 WGISD test photos. |
| `video.py` | Counts the clusters in a video, or in every video of a folder: annotated video, per-frame counts, the total. |
| `pipeline.py` | The names every script uses (the model file, the data folder, where runs and results go) and `load()`, which opens a weights file and says what it is. |
| `model/` | The model this pipeline ships ([model/README.md](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/yolo11_pipeline/model/README.md)). |
| `hpcc/` | On the HPCC: `activate.sh` for a terminal, `run.sb` for a batch job, `setup_env.sh` builds the environment. What each one does and how to change the environment: [`../hpcc/README.md`](#the-environments). |
| `tests/` | `python -m unittest discover -s tests` |
| `requirements.txt` | Python packages, with what each one is for. |

The model detects grape clusters, not berries. Outside the HPCC, fine-tuning on our own labels is two commands: `python fruit.py export-yolo` in `../sam2_pipeline/` writes `../data/yolo_dataset/`, then `python train.py --data ../data/yolo_dataset/data.yaml --model model/best.pt --imgsz 1280 --name vineyard` here. Labels made in Roboflow work the same way: export them as a YOLO segmentation dataset and point `--data` at its `data.yaml`.

### If something goes wrong

| What you see | Do this |
| --- | --- |
| `You are currently using a gateway node`, or `module(s) could not be loaded` | You are on a gateway node: `ssh dev-amd24-h200`, then paste the block again. |
| `can't open file …/train.py`, or `No module named 'ultralytics'` | Paste the whole block: it starts with the `cd` and `source hpcc/activate.sh` lines this folder needs. |
| `Killed` in the middle of a run in the terminal | The process used up the two hours of CPU time it gets on a development node. Submit the run as a batch job: `sbatch hpcc/run.sb` and then the command without `python`. |
| A job log says a download failed | Fetch the base weights once on the development node: `source hpcc/activate.sh`, then `python -c "from ultralytics import YOLO; YOLO('yolo11s-seg.pt')"` in this folder, and submit again. |
| `Missing weights: …/model/best.pt` | Incomplete clone (`git status`), or train a model (step 3) and copy it there. |
| `Missing …/wgisd_yolo/grape.yaml` | `python ../data/wgisd_yolo/prepare_wgisd.py` |
| `No training photos in …`, or `No photos in …` | `python ../data/get_wgisd.py` on a development node or on your own computer, then run the command again. |
| CUDA out of memory | Lower `--batch` (training) or `--imgsz` (video). |
| CUDA unavailable | The CPU is used. For a GPU, install a CUDA build of PyTorch (INSTALL.md). |
| `… is a base model` | A base model such as `yolo11n-seg.pt` has no grape class. Use `model/best.pt` or a trained run. |
| `No clusters found` | The table printed at the start shows what the model saw at every input size. Nothing at any size, or false positives and missed clusters: the model has only seen WGISD photos, so label our footage ([`../LABELLING.md`](#labelling-guide)) and fine-tune (step 4). |

Licences: [WGISD](https://github.com/thsant/wgisd) CC BY-NC 4.0, [Ultralytics](https://github.com/ultralytics/ultralytics) AGPL-3.0. Repository: [`../LICENSE.txt`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/LICENSE.txt).

---

## How to add a model

*From `ADDING_A_MODEL.md`.*

A model is added when it has a row on the leaderboard, scored on the same labelled val clips and by the same rules as every other model. There are three ways to add one. Take the first that fits:

| The model | What it takes | Section |
|---|---|---|
| Weights that Ultralytics opens: another YOLO size or version, or YOLOE | One command, or one entry in the lineup file. No new folder. | [A model that Ultralytics opens](#a-model-that-ultralytics-opens) |
| A model in Python that runs with the packages of the SAM 2.1 environment | One Python class and one entry in the lineup file. | [A model as a Python class](#a-model-as-a-python-class) |
| Any other model | A folder and an environment of its own, as SAM 3 has. | [A model with a pipeline of its own](#a-model-with-a-pipeline-of-its-own) |

[The row's name](#the-rows-name) says how to name the model, whichever way it is added, so that the results page knows what it is.

A block that starts with `cd` is pasted into a terminal on the development node: log in, then `ssh dev-amd24-h200` ([`hpcc/README.md`](#hpcc-instructions), "Log in"). It needs what steps 1 to 3 of that guide leave: the environments, and labelled clips marked done. Every other block holds lines for the file named above it.

### A model that Ultralytics opens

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

The first block ends with `YOLO base weights ready: yolo26s-seg.pt`. The job writes `data/runs/yolo26s_grapes_v1/weights/best.pt`, and the leaderboard ([`sam2_pipeline/README.md`](#4-the-leaderboard), step 4) scores every such run without being told. It names the row after the starting weights and the run: `yolo26s-seg · pretrained → fine-tuned on our clips (yolo26s_grapes_v1)`. `--epochs`, `--imgsz` and `--batch` change the training (`python fruit.py train-detector --help`).

**Trained elsewhere, or asked by a text prompt.** The leaderboard scores such weights from an entry under `models:` in [`sam2_pipeline/configs/lineup.yaml`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam2_pipeline/configs/lineup.yaml). A path is relative to `data/`, then to the repository:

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

**In front of SAM 3, and on a whole video.** [`sam3_pipeline/README.md`](#4-yolo-finds-the-clusters-sam-3-follows-them), step 4, gives every detector of the leaderboard a row in front of SAM 3. On a video, the weights go to `--detector` of the SAM 2.1 pipeline ([`sam2_pipeline/README.md`](#5-count-the-clusters-in-a-video), step 5) or to `--model` of a YOLO pipeline ([`yolo26_pipeline/README.md`](#4-fine-tune-on-our-own-clips), step 4).

### A model as a Python class

For a model whose code is Python and that runs with the packages of the SAM 2.1 environment. The leaderboard runs the class itself, on every val clip.

1. **The class.** Copy [`sam2_pipeline/examples/my_model.py`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam2_pipeline/examples/my_model.py) to `sam2_pipeline/examples/newmodel.py` and fill in two methods. `prepare()` loads the weights. `predict(clip, prompts)` returns one array for the clip, frames × height × width, in which a pixel holds the number of its cluster and 0 where there is none; `clip.image(t)` is frame `t`. Set `tracks = True` when a cluster keeps its number from frame to frame.
2. **A package it needs.** A line in `sam2_pipeline/requirements.txt`, then `bash hpcc/setup_env.sh` in `sam2_pipeline/` ([`hpcc/README.md`](#the-environments), "The environments"). A model that needs another version of a package SAM 2.1 uses gets a pipeline of its own instead.
3. **The entry** under `models:` in `sam2_pipeline/configs/lineup.yaml`. The file's path is relative to the lineup file, and `args` are the arguments the class is made with:

   ```yaml
     - name: NewModel · pretrained
       type: python
       class: ../examples/newmodel.py:NewModel
       args: {threshold: 0.5}
   ```

The leaderboard then scores it with the others.

### A model with a pipeline of its own

The pattern is [`sam3_pipeline/`](#sam-3-pipeline): a folder and an environment of its own, and scripts that run the model there and leave what the shared tools read. The leaderboard never runs such a model: it scores the masks the model wrote. Nothing changes in another model's folder or environment. The steps add a model called NewModel in `newmodel_pipeline/`. Put the model's own name in place of `newmodel` and `NewModel` throughout, and give its scripts the names and commands of SAM 3's (`run.py clips`, `run.py video`, `finetune.py --run`): the lines of this guide then work as they are.

A model of a family that is here already takes less. `yolo11_pipeline/` is `yolo26_pipeline/` with other names, and `sam3_1_pipeline/` is `sam3_pipeline/`. Copy the files of the relative's folder that are in git (`git ls-files yolo26_pipeline` lists them; the weights and the logs beside them stay behind), change the names in `pipeline.py`, in the three files of `hpcc/`, in `requirements.txt` and in the READMEs, build the environment as in step 1, and go on at step 5. The model a YOLO folder ships also gets an entry in the lineup file, as `yolo26 · trained on WGISD` has.

#### 1. The folder and the environment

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
| `run.py`, `finetune.py` | The model's code. It reads and writes in `data/` only ([`data/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/data/README.md)); steps 2 to 4 say what the shared tools expect there. |
| `README.md`, `model/README.md` | Step 6. |

Then build the environment:

```bash
cd ~/Capstone-MSU_Fruit/newmodel_pipeline
bash hpcc/setup_env.sh
```

It ends with the line its check prints. From then on `source hpcc/activate.sh` in the folder gives a terminal the environment, and `sbatch hpcc/run.sb run.py clips` runs a script of the folder as a batch job, with its log in `newmodel-<job id>.out`. An environment with PyTorch takes 6 to 8 GB of the 100 GB a home folder holds (`quota`). `bash hpcc/setup.sh` builds one for every folder that has `hpcc/setup_env.sh`, so the new one is built with the others for whoever sets up after this.

#### 2. The masks of the val clips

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

It prints the leaderboard with the new row beside the rows that were there, and writes `data/results/compare_<clip>.mp4`: the labels and the model's masks side by side on the first val clip. A line that starts with `✗` in place of the row says what is wrong with the masks (the table at the end of this guide). The whole leaderboard needs no lineup entry: it finds the folder by its `recipe.json` ([`sam2_pipeline/README.md`](#4-the-leaderboard), step 4). It keeps a copy of the masks it scored in a folder named after the row.

#### 3. Fine-tuning on our clips

A model is fine-tuned on the train clips only: the entries of `clips.json` with `"split": "train"` and `"status": "done"`. Their frames are in `data/dataset/JPEGImages/<clip>/` and their labels in `data/dataset/Annotations/<clip>/`, one PNG per frame in the form of step 2. Two converters are here to copy from: `export_coco` in `sam3_pipeline/finetune.py` writes the clips as a COCO dataset with one outline per cluster, and `python fruit.py export-yolo` in `sam2_pipeline/` writes them as a YOLO segmentation dataset.

Take the run's name as an argument, as `finetune.py --run grapes_v1` does: it is the name of the training round. Keep what the training writes in `data/runs/newmodel_grapes_v1/` and the fine-tuned model in the pipeline's `model/` folder. The masks of the fine-tuned model go in a folder of their own, `data/predictions/newmodel_grapes_v1/`, with the round in the row's name: `NewModel · pretrained → fine-tuned on our clips (grapes_v1)`.

#### 4. The count of a whole video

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

#### 5. The two scripts that run every model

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

#### 6. The guides

The new folder gets a `README.md` with its steps as blocks to paste, which ends with the licence of the model and its weights, and a `model/README.md` that lists the models it ships, how each was trained and where to download it. `sam3_pipeline/` has both to start from. Weights stay out of git: `.gitignore` leaves out `*.pt`, `*.pth`, `*.ckpt` and `*.onnx`. Weights with another ending need a line there, and so does a small model that is to be in git, as the two YOLO models are. A fine-tuned model is shared on the release of its training round ([`sam3_pipeline/model/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/sam3_pipeline/model/README.md)).

The other guides name every pipeline. SAM 3.1 is the pipeline that was added last, and this line lists each place in a guide or a shared script that names it:

```bash
cd ~/Capstone-MSU_Fruit
git grep -n "sam3_1" -- '*.md' '*.sh' ':!sam3_1_pipeline' ':!reproducibility/MSU_FRUIT_all_guides.md'
```

| Guide | Where the new model goes |
|---|---|
| [`README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/README.md) | A row in "The pipelines", a line in "Layout", a row in "Tests" when the folder has tests, and the model in "Tools" and in "Licence". |
| [`hpcc/README.md`](#hpcc-instructions) | Step 4: the table of what each model starts from, "Ship a winner" and "Free the space". Step 5: "How it counts" and the list of folders. "Watch the jobs": the name of its logs. "One pipeline at a time". "What `setup.sh` does": the number of scripts, the table of steps, the environments in "What it leaves in your account" and the line that removes them. The folders are built in the order of their names, so the steps after the new one move down by one. "The environments": the first table. |
| [`data/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/data/README.md) | "Folders": what it writes under `runs/` and `predictions/`. "Where the outputs are": its folder under `results/`, and where its fine-tuned model is. |
| [`reproducibility/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/reproducibility/README.md) | A line in `GUIDES` of `reproducibility/build.py` puts the new README into the one-file guide. Name the pipeline in the two sentences of that folder's README that list the pipelines, then build the file again as it says. |

`results/` needs no change: its figures and tables take a model from the name of its row.

### The row's name

The results page reads what a model is from the name of its row ([`results/README.md`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/blob/main/results/README.md), "What the page shows"). These are the shapes it knows:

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

### If something goes wrong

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
