# Scalable Fruit Yield Estimation Using Video-Based Computer Vision

CMSE 495 (Michigan State University) capstone with National Grape and MSU AgBioResearch: a computer-vision pipeline that finds, outlines, follows and counts grape clusters in GoPro, phone and drone video of vineyards.

## Final video

[![MSU_FruitVision-CMSE495_Final_Video on YouTube](https://img.youtube.com/vi/DCOlZ7SYWPY/maxresdefault.jpg)](https://youtu.be/DCOlZ7SYWPY)

[MSU_FruitVision-CMSE495_Final_Video](https://youtu.be/DCOlZ7SYWPY) on YouTube, ten minutes.

## Where each deliverable is

| Deliverable | Where |
|---|---|
| The final video | [MSU_FruitVision-CMSE495_Final_Video](https://youtu.be/DCOlZ7SYWPY) on YouTube, ten minutes |
| The results, explained, with a figure for each part | [`results/RESULTS.md`](results/RESULTS.md): the leaderboard of the latest training round, with the three rounds side by side |
| How each figure and table of the results is made | [`results/README.md`](results/README.md): two commands make them from `results/leaderboard_val.csv` |
| Install and run on the MSU HPCC | [`hpcc/README.md`](hpcc/README.md), five steps |
| Install on a laptop, with a demo | [`sam2_pipeline/INSTALL.md`](sam2_pipeline/INSTALL.md), [`yolo26_pipeline/INSTALL.md`](yolo26_pipeline/INSTALL.md), [`yolo11_pipeline/INSTALL.md`](yolo11_pipeline/INSTALL.md) |
| The labelling guide | [`LABELLING.md`](LABELLING.md) |
| How to add a model | [`ADDING_A_MODEL.md`](ADDING_A_MODEL.md) |
| The code of each model | One folder per model: [The pipelines](#the-pipelines) |
| The models | Each pipeline's `model/` folder: its README lists the models the team ships, how each was trained and where to download it. The YOLO models are in git; the fine-tuned SAM 3 models are on the [releases](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases) of their training rounds |
| Every guide as one file, and what makes a result reproducible | [`reproducibility/`](reproducibility/README.md) |
| The tests | [Tests](#tests) |
| The licence | [`LICENSE.txt`](LICENSE.txt) |

## Run it on the MSU HPCC

Five steps. [`hpcc/README.md`](hpcc/README.md) has each one as a block to paste into a terminal.

| Step | What runs | Guide |
|---|---|---|
| 1. Set up, once per person | `bash hpcc/setup.sh` | [`hpcc/README.md`](hpcc/README.md#1-set-up-once-per-person) |
| 2. Bring in the video | Globus, then `python fruit.py clips` | [`data/README.md`](data/README.md#video-from-sharepoint) |
| 3. Label clips | The labelling screen, in a Jupyter notebook | [`LABELLING.md`](LABELLING.md) |
| 4. Fine-tune every model and score them all | `bash hpcc/run_all.sh grapes_v1` | [`hpcc/README.md`](hpcc/README.md#4-fine-tune-every-model-and-score-them-all) |
| 5. Count the clusters in every video, with every model | `bash hpcc/count_rows.sh` | [`hpcc/README.md`](hpcc/README.md#5-count-the-clusters-in-every-video) |

Two results come out, both in `data/results/`: `leaderboard_val.csv` (how good each model is on our labelled clips) and `cluster_counts_by_video.csv` (each model's cluster total for each video). The leaderboard is then written up and published from the HPCC itself, with no second computer: [`results/README.md`](results/README.md).

## The pipelines

One folder and one environment per model, one shared `data/` folder. Each folder's README has that pipeline's own steps for the HPCC, as blocks to paste. A new model is added beside them: [`ADDING_A_MODEL.md`](ADDING_A_MODEL.md).

| Pipeline | What it does | On a laptop |
|---|---|---|
| **SAM 2.1** — [`sam2_pipeline/`](sam2_pipeline/README.md) | The labelling screen, fine-tuning of SAM 2.1, the leaderboard of all models, and the video pipeline: a YOLO detector finds the clusters, SAM 2.1 outlines and follows them. | [`INSTALL.md`](sam2_pipeline/INSTALL.md), or Google Colab |
| **SAM 3** — [`sam3_pipeline/`](sam3_pipeline/README.md) | Finds and follows clusters from the text prompt "grape cluster", as released (zero-shot) and fine-tuned on our clips. It can also follow the clusters a YOLO detector finds. | [Another computer](sam3_pipeline/README.md#on-another-computer) with an NVIDIA GPU |
| **SAM 3.1** — [`sam3_1_pipeline/`](sam3_1_pipeline/README.md) | The same with SAM 3.1, Meta's newer release with a faster multi-object tracker. | [Another computer](sam3_1_pipeline/README.md#on-another-computer) with an NVIDIA GPU |
| **YOLO26** — [`yolo26_pipeline/`](yolo26_pipeline/README.md) | Trains YOLO26n-seg on the public WGISD grape photos, scores it, counts clusters in video with tracker ids. | [`INSTALL.md`](yolo26_pipeline/INSTALL.md) |
| **YOLO11** — [`yolo11_pipeline/`](yolo11_pipeline/README.md) | The same scripts with YOLO11n-seg, the model the team shipped in October. | [`INSTALL.md`](yolo11_pipeline/INSTALL.md) |

**Training and fine-tuning.** The YOLO models are *trained* on the public WGISD photos (`train.py` in their folders). On our own labelled clips every model is *fine-tuned* from its starting point: SAM 2.1 from Meta's pretrained weights, YOLO26 and YOLO11 from their WGISD models, SAM 3 and SAM 3.1 from Meta's release. SAM 3 and SAM 3.1 are also scored *zero-shot*, as released. Each leaderboard row says which it is.

## Layout

```
Capstone-MSU_Fruit/
├── LABELLING.md       how to label clips
├── ADDING_A_MODEL.md  how to add a model
├── data/              everything the pipelines read and write (data/README.md)
│   ├── get_wgisd.py   fetches the public WGISD grape dataset into wgisd/ (not in git)
│   ├── wgisd_yolo/    WGISD as YOLO labels, with the 27 test photos (in git)
│   ├── videos/        the partner's video (not in git; shared by the team on the HPCC)
│   ├── dataset/       our clips and their labels (not in git; shared by the team on the HPCC)
│   ├── predictions/   every model's masks on the clips, what the leaderboard scores
│   └── results/       the leaderboard, the cluster counts, then sam2/ sam3/ sam3_1/ yolo26/ yolo11/
├── reproducibility/   every guide as one file, pinned to a commit (reproducibility/README.md)
├── results/           the latest training round, explained: RESULTS.md, its table, its figures, the scripts that make and publish them (results/README.md)
├── sam2_pipeline/     code, install guide, environment, model/
├── sam3_pipeline/     code, guide, model/
├── sam3_1_pipeline/   the same scripts for SAM 3.1
├── yolo26_pipeline/   code, install guide, model/
├── yolo11_pipeline/   the same scripts with the YOLO11 model
└── hpcc/              setup.sh, run_all.sh, count_rows.sh: the workflow as HPCC batch jobs
```

Four rules: code lives in `<pipeline>/`; each pipeline runs in an environment of its own; everything it reads or writes lives in `data/`; `<pipeline>/model/` holds the model that pipeline ships. `results/` stands outside them: it keeps the latest round's table and figures in git, with the scripts that make them and publish them from the HPCC.

## Reproducibility

[`reproducibility/`](reproducibility/README.md): every guide of this repository as one file, pinned to a commit, and what a result needs so that it can be traced back to the video, the clips, the model and the code that made it.

## Data

- **Our video:** vineyard video (GoPro, phone, DJI) from National Grape, in a SharePoint folder. It is not in git; it reaches the HPCC through Globus ([`data/README.md`](data/README.md#video-from-sharepoint)).
- **Public data:** the Embrapa WGISD grape dataset (CC BY-NC 4.0). It is not in git either: `python data/get_wgisd.py` fetches it from its own repository into `data/wgisd/` ([`data/README.md`](data/README.md#the-wgisd-dataset)). Its 27 test photos are in git, in `data/wgisd_yolo/`.

## Tests

Each runs in its folder, with that folder's environment active: on the HPCC after `source hpcc/activate.sh`, on a laptop after the install of its guide.

| Folder | Command | What it checks | Guide |
|---|---|---|---|
| `sam2_pipeline/` | `python tests/test_install.py` | The install: every package loads, SAM 2.1 outlines and follows a shape through three frames, and the scoring code gives a perfect prediction a perfect score. About a minute the first time; ends with `INSTALL OK`. | [`sam2_pipeline/INSTALL.md`](sam2_pipeline/INSTALL.md#4-test-the-install) |
| `sam2_pipeline/` | `python -m unittest discover -s tests` | The labelling tools, without a GPU, on clips made for the test: opening the labelling screen changes no file, drafting fills only the clips without labels, and a clip a teammate begins in the meantime is left alone. Seconds; ends with `OK`. | [`LABELLING.md`](LABELLING.md) |
| `yolo26_pipeline/`, `yolo11_pipeline/` | `python -m unittest discover -s tests` | Without a GPU: the folders the pipeline reads, the WGISD labels, the video with the clusters drawn in, and the choice of the input size. Seconds; ends with `OK`. | [`yolo26_pipeline/INSTALL.md`](yolo26_pipeline/INSTALL.md#4-test-the-install), [`yolo11_pipeline/INSTALL.md`](yolo11_pipeline/INSTALL.md#4-test-the-install) |
| `results/` | `python -m unittest discover -s tests` | The results page holds the tables and the figures of its leaderboard, the scripts read every kind of row, and `publish.py` publishes a round once, against stand-ins for GitHub. Under a minute; ends with `OK`. | [`results/README.md`](results/README.md#check) |

## Tools

Python · PyTorch · Segment Anything (SAM 2.1, SAM 3, SAM 3.1) · Ultralytics YOLO (YOLO26, YOLO11, YOLOE) · OpenCV · Jupyter / Google Colab · MSU HPCC

## Licence

This repository: [`LICENSE.txt`](LICENSE.txt), a BSD 2-Clause licence. What it builds on keeps its own terms: Meta's SAM 2 code and weights are Apache 2.0, SAM 3 and SAM 3.1 are under Meta's SAM License, Ultralytics YOLO is AGPL-3.0, and the WGISD photos are CC BY-NC 4.0. The partner's video and our labelled clips belong to National Grape and are not in this repository.
