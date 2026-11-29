# yolo11_pipeline/model — the YOLO11 model the team ships

`best.pt` is the default model of every script in this pipeline and the "yolo11 · trained on WGISD" row of the leaderboard in `sam2_pipeline`. It is 5.8 MB and committed in git.

## best.pt

| | |
|---|---|
| Model | YOLO11n-seg (trained with Ultralytics 8.3.70; runs under 8.4), from Ultralytics' pretrained `yolo11n-seg.pt` |
| Trained on | WGISD train split, 94 photos; validated on 16 |
| Command | `python train.py` (50 epochs, imgsz 512, batch 2, seed 42, patience 20); the run is in `../../data/runs/yolo11/wgisd/` |
| Trained | October 2026, 4 GB NVIDIA GPU, 12 minutes |
| Validation (16 photos) | mask mAP@0.50 0.833 |
| **Test (27 held-out photos)** | **box mAP@0.50 0.810**, mAP@0.50:0.95 0.486 · **mask mAP@0.50 0.819**, mAP@0.50:0.95 0.469 |
| Count test (27 photos, conf 0.25) | MAE 2.11 clusters per photo; 396 predicted vs 407 by hand (the best conf) |

On WGISD photos it is scored at `imgsz` 512, the size it was trained at; on video the size depends on how big the clusters look in the footage, and `video.py` picks it (`--imgsz auto`). These are scores on WGISD photos; the number that matters is the leaderboard on our own clips (`python fruit.py evaluate` in `sam2_pipeline/`). Its cluster totals on the partner's videos are in `../../data/results/cluster_counts_by_video.csv` once `hpcc/count_rows.sh` has run ([`../../hpcc/README.md`](../../hpcc/README.md#5-count-the-clusters-in-every-video), step 5).

## Replacing it

Train and score a run ([`../README.md`](../README.md), step 3). If it is better, copy it here and update the table above; with a run named `wgisd_s1024`:

```bash
cd ~/Capstone-MSU_Fruit/yolo11_pipeline
cp ../data/runs/yolo11/wgisd_s1024/weights/best.pt model/best.pt
```

The model is small enough for git. Send it and the table to the team from the same computer; on the HPCC that needs the GitHub login of [`../../hpcc/README.md`](../../hpcc/README.md#1-set-up-once-per-person), step 1:

```bash
cd ~/Capstone-MSU_Fruit/yolo11_pipeline
git add model
git commit -m "YOLO11: the model of run wgisd_s1024"
git pull --rebase --autostash
git push
```

## Trained on WGISD

| File | Started from | Trained on | Mask mAP50 (val → test) | Download |
|---|---|---|---|---|
| best.pt | Ultralytics' yolo11n-seg.pt | WGISD (94 training images), 50 epochs, October 2026 | 83.3 → 81.9 | [best.pt](best.pt) |
