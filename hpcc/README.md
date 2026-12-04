# hpcc/ — the workflow on the MSU HPCC

Five steps. Every block can be pasted into a terminal as it is.

## Log in

Use your NetID in place of `netid`. Paste the two lines one at a time: `ssh` swallows whatever is pasted after it.

```bash
ssh netid@hpcc.msu.edu
```

```bash
ssh dev-amd24-h200
```

The first line lands on a gateway node, which runs no software and refuses `sbatch`. The second goes to a development node, where everything below is typed: the prompt then shows `dev-amd24-h200`.

## 1. Set up, once per person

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

**GitHub, to publish from the HPCC.** Only whoever publishes a round or sends a model to the team from the HPCC needs this; every other block of this guide runs without it. A round's results page, its leaderboard and its models go to GitHub from the HPCC itself, so that publishing a round needs no second computer ([`results/README.md`](../results/README.md), "After a new leaderboard"). For that the HPCC has to act on GitHub in your name, and you have to be a collaborator of the repository. Log in, once:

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

## 2. Bring in the video

Once for the team, and again when the partner sends new video: the video goes from SharePoint to the team's shared folder with Globus, then one block cuts it into clips. [`data/README.md`](../data/README.md#video-from-sharepoint), "Video from SharePoint", has the three steps and the block. When a teammate has done it, there is nothing to do here: your clone reads the same folder.

## 3. Label clips

In a Jupyter notebook on the HPCC you draw one box around each cluster, and SAM 2.1 outlines it and follows it through the clip: [`LABELLING.md`](../LABELLING.md). The `val` clips come first, at least 8 from at least 2 videos, then as many `train` clips as you can. Labels made in Roboflow or CVAT come in with `fruit.py import-coco` / `import-yolo` ([`sam2_pipeline/README.md`](../sam2_pipeline/README.md#labels-made-elsewhere), "Labels made elsewhere").

## 4. Fine-tune every model and score them all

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

- **A detector in front of SAM 3.** [`sam3_pipeline/README.md`](../sam3_pipeline/README.md#4-yolo-finds-the-clusters-sam-3-follows-them), step 4: three blocks, one row per detector.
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

Then the leaderboard once more, so that every row is in it ([`sam2_pipeline/README.md`](../sam2_pipeline/README.md#4-the-leaderboard), step 4). Three things follow.

**Write the round up.** [`results/README.md`](../results/README.md#after-a-new-leaderboard), "After a new leaderboard": two commands draw the figures and write the tables of the results page from the new leaderboard, and a third publishes the page and the leaderboard from the HPCC.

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

## 5. Count the clusters in every video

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

## Watch the jobs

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

## One pipeline at a time

Each pipeline's README has its own steps as blocks to paste: [SAM 2.1](../sam2_pipeline/README.md), [SAM 3](../sam3_pipeline/README.md), [SAM 3.1](../sam3_1_pipeline/README.md), [YOLO26](../yolo26_pipeline/README.md), [YOLO11](../yolo11_pipeline/README.md). They use two kinds of command:

- **In the terminal**, for what takes a few minutes: `source hpcc/activate.sh` in the pipeline's folder, then the command. A process on a development node gets two hours of CPU time; the activate scripts keep a program to 8 CPU threads so that this lasts.
- **As a batch job**, for training and for whole folders of video: `sbatch hpcc/run.sb …` from the pipeline's folder.

The development node's four GPUs are shared with everyone who is logged in, and a command in the terminal starts on the first one. When that one is full of another person's program, the command stops with `CUDA out of memory`. This line picks the GPU with the most free memory for every command that follows in the same terminal:

```bash
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -nr | head -n 1 | cut -d, -f1)
```

A batch job gets a GPU of its own. Before an `sbatch` line in a terminal where the line above was used: `unset CUDA_VISIBLE_DEVICES`.

## Getting a better model

- **Labels decide everything.** More labelled clips from more videos (rows, light, cameras) beat more training steps on the same clips.
- **SAM 2.1:** start at 3000 steps; then `--lr`, `--encoder yes` (trains the image backbone too; needs a 40 GB GPU) and `--init` (continue from an earlier run). `python fruit.py train --help`.
- **YOLO on our clips:** `train-detector` trains at 1280 px for 100 epochs; next try `--epochs 200`, or a bigger base (`--base yolo26s-seg.pt`).
- **SAM 3 and SAM 3.1:** `finetune.py --epochs 40`, or `--resolution 768` if the GPU runs out of memory.
- **The video pipeline with both fine-tuned:** [`sam2_pipeline/README.md`](../sam2_pipeline/README.md), step 5. To score that pair on the leaderboard, switch on its entry in `sam2_pipeline/configs/lineup.yaml`, the first one under "more you can switch on": delete the `# ` at the start of its four lines and put the run's name in place of `grapes_v1`. Then run the leaderboard again ([`sam2_pipeline/README.md`](../sam2_pipeline/README.md#4-the-leaderboard), step 4).

## What `setup.sh` does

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

- **Steps 2 to 7 are every folder of the repository that has `hpcc/setup_env.sh`**: SAM 2.1 first, the others in the order of their names. A folder added later is built the same way ([Adding a model](#adding-a-model)).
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

## The environments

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
| `sam2_pipeline/environment.yml` | The SAM 2.1 environment for a laptop ([`INSTALL.md`](../sam2_pipeline/INSTALL.md)). The HPCC does not use it. | `conda env create` |

**Change an environment.** Edit the file, then run that pipeline's `setup_env.sh` again on a development node. It keeps what is there and installs what is new.

| To change | Edit | Then |
|---|---|---|
| A package: add one, or fix its version | The pipeline's `requirements.txt` | Run `setup_env.sh` again. A package taken off the list stays installed until it is uninstalled or the environment is built from scratch. |
| The version of Meta's `sam3` code | The `sam3[train]` line of `requirements.txt`: end it with `@` and a commit of Meta's repository. Leave it as it is to get Meta's newest code. | After `source hpcc/activate.sh`: `python -m pip uninstall -y sam3`. Then run `setup_env.sh` again. Without the uninstall, pip keeps the copy that is installed. |
| The version of Meta's SAM 2 code | `SAM2_COMMIT` in `sam2_pipeline/hpcc/setup_env.sh` and in `sam2_pipeline/fruit_sam2.py` | Delete `~/.fruit_sam2/sam2_repo`, then run `setup_env.sh` again. |
| The PyTorch or CUDA build | The `--index-url` line of `setup_env.sh`. `cu126` is the CUDA 12.6 build. | After `source hpcc/activate.sh`: `python -m pip uninstall -y torch torchvision`. Then run `setup_env.sh` again. |
| The Python version | `python=3.12` in `setup_env.sh` | Delete the environment's folder, then run `setup_env.sh` again. |
| Where the SAM 2.1 environment is kept | `ENV_DIR` in `sam2_pipeline/hpcc/config.sh` | Run `setup_env.sh` again, delete the old folder, and give the new path in the Jupyter form ([`LABELLING.md`](../LABELLING.md), step 1). |
| Where another environment is kept | The default path in its `setup_env.sh`, `activate.sh` and `run.sb`, and where `hpcc/run_all.sh` and `hpcc/count_rows.sh` name it | Run `setup_env.sh` again, then delete the old folder. |
| An environment for a new model | The new folder's `requirements.txt` and `hpcc/setup_env.sh` ([Adding a model](#adding-a-model)) | `bash hpcc/setup.sh` finds the folder and builds its environment with the others. |
| The team's shared folder | The `SHARED` line of `hpcc/share_data.sh` | In each clone: remove the links `data/videos`, `data/dataset` and `data/wgisd`, then `bash hpcc/share_data.sh`. |
| An environment that no longer works | Nothing | Delete its folder, then run `setup_env.sh` again. |

## Adding a model

A new model gets a folder of its own and an environment of its own. Nothing changes in another model's folder or environment, and `hpcc/setup.sh`, the leaderboard and the results page find the new model by themselves.

1. **The folder.** `<name>_pipeline/` beside the others: the model's code, a `requirements.txt`, a `model/` folder for the weights it ships, and a README with its steps as blocks to paste. It reads and writes in `data/` like every pipeline ([`data/README.md`](../data/README.md)).
2. **The environment.** Copy `hpcc/setup_env.sh`, `hpcc/activate.sh` and `hpcc/run.sb` from `sam3_pipeline/` and change the names, the check at the end of `setup_env.sh` and what the job asks for. The environment is `~/envs/fruit_<name>`. `bash hpcc/setup.sh` builds one for every folder that has `hpcc/setup_env.sh`.
3. **The leaderboard.** Write what the model draws on the labelled val clips into a folder `data/predictions/<any name>/`:
   - `<clip>/<frame>.png` for every frame of every val clip, named like the frame in `data/dataset/JPEGImages/<clip>/`. A pixel's value is the number of the cluster it belongs to, 0 where there is none, and a cluster keeps its number through the clip.
   - `recipe.json`, in which `"row"` is the model's name on the leaderboard.

   The val clips are the entries of `data/dataset/clips.json` with `"split": "val"` and `"status": "done"`. The leaderboard ([`sam2_pipeline/README.md`](../sam2_pipeline/README.md#4-the-leaderboard), step 4) then scores the folder like every other model, and the model itself only ever runs in its own environment. `cmd_clips` and `write_recipe` in `sam3_pipeline/run.py` write such a folder. A weights file that Ultralytics can open can be named in `sam2_pipeline/configs/lineup.yaml` instead, which runs it in the SAM 2.1 environment ([`sam2_pipeline/README.md`](../sam2_pipeline/README.md#scoring-any-model), "Scoring any model").
4. **The row's name.** The results page reads what a model is from its name ([`results/README.md`](../results/README.md)): `<model> · … · zero-shot` or `<model> · … · pretrained` for a model as it was released, `<model> · … → fine-tuned on our clips (<run name>)` for one trained on our clips, `<detector> → <model> …` for a detector in front of a model.
5. **The two scripts that run every model.** `hpcc/run_all.sh` and `hpcc/count_rows.sh` name each pipeline's jobs. Add the new model's jobs beside the SAM 3 ones, which are the pattern: skipped when the environment is missing, submitted from the model's folder through its `hpcc/run.sb`, and in `run_all.sh` added to `DEPS`, so that the leaderboard waits for them. A whole video's count is one line in `data/results/cluster_counts.csv`, with the columns `video`, `model`, `clusters`, `seconds`, `pipeline` and `written`.
6. **The guides.** A row in "The pipelines" of the [root README](../README.md) and in the tables of [The environments](#the-environments) and [What `setup.sh` does](#what-setupsh-does).

## If something goes wrong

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
| After step 5 a video has no SAM 3.1 total in `cluster_counts_by_video.csv`, and the `sam3_1-…` log says `as many as --max-objects lets it` | The model reached the number of clusters it follows at once and left some out, so that video got no total. [`sam3_1_pipeline/README.md`](../sam3_1_pipeline/README.md), "If something goes wrong", says how to count it. |
| `gh: command not found`, or `gh is not in this environment` | `gh` is in the results environment, which has not been built yet or was built before `gh` was part of it. On a development node, in `results/`: `bash hpcc/setup_env.sh`. |
| `Not ready to publish from this clone` | Each line under it names what is missing. The GitHub login and your name for commits are the two blocks of step 1. |
| `could not read Username for 'https://github.com'` from `git push` | git does not use your GitHub login. In `results/`, after `source hpcc/activate.sh`: `gh auth setup-git`. |
