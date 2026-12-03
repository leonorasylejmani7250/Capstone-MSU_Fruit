# data/ — everything the pipelines read and write

One folder for all the pipelines. For the SAM 2.1 pipeline it is the project folder, so its commands need no `--project` inside the repository.

## Folders

| Folder | What it holds | In git |
|---|---|---|
| `videos/` | The partner's video, in any folder structure. On the HPCC a link to the team's shared folder (section below). | no |
| `dataset/` | Our clips and their labels: `JPEGImages/<clip>/` frames, `Annotations/<clip>/` masks (pixel value = cluster number), `clips.json` (split, source video, draft or done, who labels it). On the HPCC a link to the team's shared folder. | no |
| `results/` | Every output (next table). | no; the latest leaderboard is kept in [`../results/`](../results/README.md) |
| `predictions/<model>/` | What each model drew on the clips, in the format of `Annotations/`; the leaderboard scores these. | no |
| `boxes/<detector>/` | Each detector's boxes on the labelled val clips (`fruit.py boxes`), which SAM 3 follows in `run.py clips --boxes`. | no |
| `models/` | Fine-tuned SAM 2.1 weights, each with a `.json` recipe. | no |
| `runs/` | Training runs: `runs/<name>/` (SAM 2.1 fine-tuning and `train-detector`), `runs/yolo26/<name>/` and `runs/yolo11/<name>/` (YOLO on WGISD), `runs/sam3_<name>/` and `runs/sam3_1_<name>/`. `train-detector` and the SAM 3 and SAM 3.1 fine-tuning keep the copy of our clips they train on in the run's `dataset/`. `run_all_<name>.txt`: the jobs `hpcc/run_all.sh` submitted for that name. The SAM 3 and SAM 3.1 folders take about 10 GB each: [`../hpcc/README.md`](../hpcc/README.md#4-fine-tune-every-model-and-score-them-all), step 4, "Free the space", says when they can go. | `yolo11/wgisd/` |
| `wgisd/` | Public Embrapa WGISD grape dataset: 300 photos, 137 of them with hand-drawn cluster masks (CC BY-NC 4.0). Fetched by `get_wgisd.py` (section below). On the HPCC a link to the team's shared folder. | no |
| `wgisd_yolo/` | WGISD as YOLO labels (`train/` 94 photos, `val/` 16, `test/` 27), `grape.yaml`, and `prepare_wgisd.py`, which rebuilds the labels. | the labels and the 27 test photos; `get_wgisd.py` copies the other photos in |
| `yolo_dataset/` | Our labelled clips exported for YOLO by `fruit.py export-yolo`. | no |
| `demo/`, `count_test/` | What the two SAM 2.1 notebooks make. Delete to start over. | no |

## Where the outputs are

Everything lands in `results/`. Every command prints the path it wrote.

| Output | File |
|---|---|
| The leaderboard: every model on our labelled val clips | `results/leaderboard_val.csv`, per cluster in `leaderboard_val_details.csv`, side by side in `compare_<clip>.mp4` |
| Cluster totals: every model on every row video | `results/cluster_counts.csv` (one line per video and model), `cluster_counts_by_video.csv` (one row per video) |
| A pipeline's overlay videos and per-frame counts | `results/sam2/`, `results/yolo26/`, `results/yolo11/`, `results/sam3/`, `results/sam3_1/` |
| What every detector sees in one video (`fruit.py check`) | `results/check/<video>/` |
| YOLO on the WGISD test photos | `results/yolo26/count_test.csv`, `count_test/`, `evaluate_<split>.csv` (the same under `yolo11/`) |
| Fine-tuned models | SAM 2.1: `models/`. YOLO: `runs/<name>/weights/best.pt`. SAM 3 and SAM 3.1: the pipeline's `model/` folder. |

The models the team ships are copied from here into each pipeline's `model/` folder.

## The WGISD dataset

The public photos are not in git. One command fetches them from the dataset's own repository, <https://github.com/thsant/wgisd> (420 MB), checks every file against `wgisd_files.sha256` and copies the YOLO training photos into `wgisd_yolo/images/`:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
source hpcc/activate.sh
python ../data/get_wgisd.py
```

Only two things need it: training a YOLO model on WGISD, and rebuilding the labels. The 27 test photos are in git, and the SAM 2.1 demo downloads its own four photos. Running it again fetches only what is missing; with `--check` it only reports. On the HPCC `bash hpcc/setup.sh` runs it, and the dataset is stored once, in the team's shared folder. On a laptop it is the last line alone, in a pipeline folder with its environment active.

## Video from SharePoint

The video lives once, in the team's folder on the research space, and every clone links to it. `bash hpcc/setup.sh` makes the link ([`hpcc/README.md`](../hpcc/README.md)).

To bring in new video:

1. **OneDrive on the web.** Open the shared SharePoint folder, select the new videos, *Copy to* a folder of your own such as *My files / FRUIT_videos*. Globus cannot open a folder that is only shared with you.
2. **Globus**, <https://app.globus.org/file-manager>. Left panel: `msu#onedrive`, *My files / FRUIT_videos*, select all. Right panel: `msuhpcc`, path `/mnt/ufs18/rs/MSU-Fruit/videos/`. In *Transfer & Timer Options* tick *sync - only transfer new or changed files* (*modification time is newer*) and *preserve source file modification times*; leave *delete files on destination* off. *Start*.
3. **On the HPCC**, when the transfer is done, in a terminal on a development node ([`hpcc/README.md`](../hpcc/README.md), "Log in"):

   ```bash
   cd ~/Capstone-MSU_Fruit/sam2_pipeline
   source hpcc/activate.sh
   chmod -R g+rwX /mnt/research/MSU-Fruit/videos
   python fruit.py clips
   ```

   The `chmod` line lets the rest of the team read and replace the files that arrived; for files a teammate brought in it prints `Operation not permitted`, which does no harm. `fruit.py clips` then cuts 16-frame clips from every video that has none yet and gives each new clip its split, `train` or `val`. It prints one line per video with the number of clips it cut, then the list of all clips and how many of them are labelled. The clips are in `dataset/`, ready to be labelled ([`../LABELLING.md`](../LABELLING.md)).

Any folder structure and any file names work: every video under `videos/` is read, at any depth. Clips are named after the video's path, so two cameras' `DJI_0001.MP4` in different folders do not collide. A second `fruit.py clips` cuts clips only from new videos and never moves a clip between train and val. Footage that should not be used goes into a folder whose name starts with a dot, such as `videos/.unused/`.

A single video from a laptop, under 1 GB: in OnDemand (<https://ondemand.hpcc.msu.edu>) open *Files*, go to `/mnt/research/MSU-Fruit/videos` and *Upload*. A bigger one, in a terminal on the laptop: `rsync -av row3.mp4 netid@rsync.hpcc.msu.edu:/mnt/research/MSU-Fruit/videos/` with your file and your NetID. That gateway takes no password, only an SSH key, which ICER's page sets up: <https://docs.icer.msu.edu/SSH_Key-Based_Authentication/>. Then the block of step 3.

## Licences

WGISD, including the test photos in `wgisd_yolo/`: CC BY-NC 4.0, Embrapa (<https://github.com/thsant/wgisd>; `wgisd/LICENSE` once fetched). Partner video: National Grape's, for this project only.
