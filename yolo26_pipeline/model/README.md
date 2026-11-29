# yolo26_pipeline/model — the YOLO26 model the team ships

`best.pt` is the default model of every script in this pipeline and the "yolo26 · trained on WGISD" row of the leaderboard in `sam2_pipeline`. It is 6.6 MB and committed in git.

## best.pt

| | |
|---|---|
| Model | YOLO26n-seg (Ultralytics 8.4.198), from Ultralytics' pretrained `yolo26n-seg.pt` |
| Trained on | WGISD train split, 94 photos; validated on 16 |
| Command | `python train.py` (50 epochs, imgsz 512, batch 2, seed 42, patience 20) |
| Trained | 2 November 2026, 2-core CPU, 80 minutes; best epoch 49 |
| Validation (16 photos) | box mAP@0.50 0.832 · mask mAP@0.50 0.827 |
| **Test (27 held-out photos)** | **box mAP@0.50 0.826**, mAP@0.50:0.95 0.497 · **mask mAP@0.50 0.822**, mAP@0.50:0.95 0.481 |
| Count test (27 photos, conf 0.25) | MAE 2.30 clusters per photo; 405 predicted vs 407 by hand (conf 0.30 the same MAE; higher and lower are worse) |
| With SAM 2.1 behind it (`../../sam2_pipeline/count_test.ipynb`) | MAE 2.67; 371 predicted vs 407 |

On WGISD photos it is scored at `imgsz` 512, the size it was trained at; on video the size depends on how big the clusters look in the footage, and `video.py` picks it (`--imgsz auto`). These are scores on WGISD photos; the number that matters is the leaderboard on our own clips (`python fruit.py evaluate` in `sam2_pipeline/`). Its cluster totals on the partner's videos are in `../../data/results/cluster_counts_by_video.csv` once `hpcc/count_rows.sh` has run ([`../../hpcc/README.md`](../../hpcc/README.md#5-count-the-clusters-in-every-video), step 5).

## Replacing it

Train and score a run ([`../README.md`](../README.md), step 3). If it is better, copy it here and update the table above; with a run named `wgisd_s1024`:

```bash
cd ~/Capstone-MSU_Fruit/yolo26_pipeline
cp ../data/runs/yolo26/wgisd_s1024/weights/best.pt model/best.pt
```

The model is small enough for git. Send it and the table to the team from the same computer; on the HPCC that needs the GitHub login of [`../../hpcc/README.md`](../../hpcc/README.md#1-set-up-once-per-person), step 1:

```bash
cd ~/Capstone-MSU_Fruit/yolo26_pipeline
git add model
git commit -m "YOLO26: the model of run wgisd_s1024"
git pull --rebase --autostash
git push
```

## Trained on WGISD

| File | Started from | Trained on | Mask mAP50 (val → test) | Download |
|---|---|---|---|---|
| best.pt | Ultralytics' yolo26n-seg.pt | WGISD (94 training images), 50 epochs, 2 Nov 2026 | 82.7 → 82.2 | [best.pt](best.pt) |
