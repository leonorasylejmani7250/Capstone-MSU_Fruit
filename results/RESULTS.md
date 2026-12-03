# Results: how well each model finds grape clusters

**Short version:** SAM 3 fine-tuned on our labelled clips is the best model that works without a person, at F1 62.5 in the third training round, up from 42.6 for SAM 3 as Meta released it. Three rounds were trained, on 1, 32 and 82 labelled clips (`v1`, `v2`, `v3`). The step from 1 clip to 32 did the most: it lifted the YOLO detectors in front of SAM 3 by 17 to 18 points. The step from 32 clips to 82 moved no model by more than 4 points. Round `v2` is also where SAM 3 began to find fewer clusters: it got more precise, and its count dropped from 2.4 clusters short per frame to 5.0 short, which round `v3` did not bring back. Even the best model finds only about 54% of the grape clusters in a frame, no model finds more than 58%, and almost every automatic model counts too few.

The numbers come from [`leaderboard_val.csv`](leaderboard_val.csv) in this folder, the table of training round `grapes_v3` (December 2026). It holds the models of all three rounds, scored on the same clips. The same file is on the [`grapes_v3` release](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v3). [`make_figures.py`](make_figures.py) draws the figures from it and [`make_tables.py`](make_tables.py) writes the tables. The text is written by hand, so a new training round needs an update here ([`README.md`](README.md)).

## The test

- **33 val clips held out from training:** 528 frames, 1,050 labelled grape clusters, about 18 per frame. They come from eight videos that no model was trained on. Eight of the clips show no cluster at all.
- Every model is scored on the same clips and labels.
- **The test grew with the labelling, and it got harder.** The page of round `v2` was scored on the first 12 of these clips, which show crowded rows: 29 clusters per frame. The 21 clips added since show 12 per frame, and every automatic model scores lower on them: SAM 3 `v2` has F1 69.6 on the first 12 and 51.9 on the 21. So the numbers here are lower than on the page of round `v2`, and a number from that page is not to be compared with one from this page. Here every model of every round is scored on all 33.
- **Three training rounds are in the tables.** `v1` models were trained on the one training clip labelled by mid-November, `v2` models on the 32 labelled by late November, `v3` models on the 82 labelled by early December. [The three training rounds](#the-three-training-rounds) compares them.
- There are two kinds of model, scored on different scales. Don't compare a number in one table with a number in the other.
  - **Automatic:** the model finds the clusters by itself. Counting fruit needs this.
  - **Prompted:** a person marks each cluster on the first frame, with a box or one click, and the model follows it through the clip.

## Automatic models

![F1 of each automatic model, as bars from best to worst, coloured by training round](figures/f1.png)

<!-- table: automatic -->

| Model | Round | F1 | Precision % | Recall % | Clusters found (of 1050) | Count error / frame | Count bias / frame |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SAM 3, fine-tuned | v3 | 62.5 | 74.6 | 53.7 | 882 | 6.5 | −5.1 |
| SAM 3, fine-tuned | v2 | 61.8 | 73.5 | 53.3 | 904 | 6.4 | −5.0 |
| SAM 3, fine-tuned | v1 | 59.2 | 63.7 | 55.3 | 1176 | 5.4 | −2.4 |
| Our YOLO → fine-tuned SAM 3 | v3 | 59.0 | 63.4 | 55.1 | 981 | 4.5 | −2.4 |
| YOLO26 (WGISD, then our clips) → fine-tuned SAM 3 | v2 | 58.9 | 65.8 | 53.2 | 918 | 5.3 | −3.5 |
| SAM 3.1, fine-tuned | v3 | 58.8 | 77.4 | 47.3 | 606 | 7.4 | −7.0 |
| YOLO26 (WGISD, then our clips) → fine-tuned SAM 3 | v3 | 58.2 | 58.8 | 57.7 | 1132 | 4.3 | −0.4 |
| YOLO11 (WGISD, then our clips) → fine-tuned SAM 3 | v3 | 58.2 | 59.9 | 56.6 | 1048 | 4.9 | −1.0 |
| Our YOLO → fine-tuned SAM 3 | v2 | 57.6 | 65.6 | 51.3 | 873 | 5.9 | −4.0 |
| SAM 3.1, fine-tuned | v2 | 56.7 | 75.4 | 45.5 | 617 | 7.4 | −7.2 |
| YOLO11 (WGISD, then our clips) → fine-tuned SAM 3 | v2 | 56.0 | 61.5 | 51.4 | 971 | 5.1 | −3.0 |
| SAM 3.1, fine-tuned | v1 | 54.0 | 61.8 | 48.0 | 804 | 6.2 | −4.0 |
| YOLO26 (WGISD only) → pretrained SAM 2.1 base_plus | — | 50.9 | 81.2 | 37.0 | 522 | 10.8 | −9.9 |
| SAM 3, as released | — | 42.6 | 77.3 | 29.4 | 431 | 11.4 | −11.2 |
| YOLO26 (WGISD, then our clips) → fine-tuned SAM 3 | v1 | 41.0 | 44.9 | 37.7 | 958 | 9.2 | −2.9 |
| Our YOLO → fine-tuned SAM 3 | v1 | 40.9 | 40.6 | 41.1 | 1123 | 11.2 | +0.2 |
| SAM 3.1, as released | — | 40.4 | 79.6 | 27.0 | 329 | 12.0 | −12.0 |
| YOLO11 (WGISD, then our clips) → fine-tuned SAM 3 | v1 | 38.3 | 49.1 | 31.4 | 707 | 9.9 | −6.5 |
| YOLO26 (WGISD, then our clips) alone | v3 | 25.8 | 78.5 | 15.4 | 806 | 14.9 | −14.6 |
| Our YOLO alone | v3 | 24.7 | 81.9 | 14.6 | 734 | 15.0 | −14.9 |
| YOLO26 (WGISD, then our clips) alone | v2 | 24.0 | 82.6 | 14.1 | 694 | 15.2 | −15.0 |
| Our YOLO alone | v1 | 23.1 | 67.0 | 14.0 | 855 | 15.1 | −14.4 |
| YOLO11 (WGISD, then our clips) alone | v3 | 23.0 | 76.4 | 13.6 | 792 | 15.2 | −14.9 |
| Our YOLO alone | v2 | 22.3 | 84.1 | 12.9 | 624 | 15.4 | −15.4 |
| YOLO11 (WGISD, then our clips) alone | v2 | 19.4 | 82.7 | 11.0 | 620 | 15.8 | −15.7 |
| YOLO26 (WGISD only) alone | — | 13.5 | 85.2 | 7.3 | 344 | 16.7 | −16.6 |
| YOLO26 (WGISD, then our clips) alone | v1 | 11.5 | 67.4 | 6.3 | 554 | 16.7 | −16.4 |
| YOLO11 (WGISD only) alone | — | 10.8 | 75.1 | 5.8 | 315 | 16.9 | −16.7 |
| YOLO11 (WGISD, then our clips) alone | v1 | 10.1 | 66.1 | 5.5 | 451 | 16.9 | −16.6 |
| YOLOE text prompt → pretrained SAM 2.1 base_plus | — | 2.7 | 82.6 | 1.4 | 12 | 17.8 | −17.8 |
| YOLOE text prompt alone | — | 0.1 | 53.8 | 0.1 | 9 | 18.1 | −18.1 |

<!-- end of table -->

- **Round** is the training round of the model, or of both models in a chain. A dash means the model was not trained on our clips.
- **Our YOLO** is Ultralytics' `yolo26n-seg` trained on our labelled clips (runs `yolo_grapes_v1`, `yolo_grapes_v2`, `yolo_grapes_v3`).
- **YOLO26 / YOLO11 (WGISD, then our clips)** were first trained on WGISD, then on our clips (runs `yolo26_grapes_v3`, `yolo11_grapes_v3` and their `v1` and `v2` versions).
- **A → B** means model A finds the clusters, then B outlines them and follows them through the clip.
- **SAM 3 / SAM 3.1** without a detector are asked for "grape cluster" by text. **YOLOE** is asked the same way.
- **WGISD** is a public grape-image dataset (Embrapa Wine Grape Instance Segmentation Dataset), not our footage.

What the columns mean:

- **F1** (0–100): one score that balances precision and recall. Higher is better.
- **Precision:** of the clusters the model marked, the share that match a labelled cluster.
- **Recall:** of the labelled clusters in each frame, the share the model found.
- **Clusters found:** how many tracks the model produced, next to the 1,050 labelled ones. It can be more than 1,050 when a model splits a cluster or marks things that aren't clusters.
- **Count error / frame:** the average gap between the model's count and the labelled count in a frame, whichever way it's off.
- **Count bias / frame:** the same gap keeping its sign, so too many in one frame cancels too few in another. Negative means the model counts too few on average.

### The same columns as pictures

Precision and recall of every model. A model is better the further it sits up and to the right, and the curved lines join the points with the same F1.

![Precision against recall of each automatic model, with lines of equal F1 and an arrow from each round of a model to its next](figures/precision_recall.png)

The same two numbers as clusters in an average frame. The blue bar is what a model finds of the 18.1 labelled clusters, the pale part is what it misses, and the orange bar is its marks that match no labelled cluster.

![For each automatic model, the clusters found, missed and wrongly marked in an average frame](figures/marks_per_frame.png)

The three count columns.

![Count bias per frame, count error per frame and tracks over the clips of each automatic model](figures/counting.png)

## Which YOLO works best in front of fine-tuned SAM 3

F1 of every detector alone and in front of each model that follows its boxes. The last row is SAM 3 finding the clusters itself from the text prompt.

<!-- table: detectors -->

| Detector | Round | Alone | → SAM 2.1 base_plus, pretrained | → SAM 3 `v1` | → SAM 3 `v2` | → SAM 3 `v3` |
| --- | --- | --- | --- | --- | --- | --- |
| Our YOLO | v3 | 24.7 |  | 58.2 | 58.7 | 59.0 |
| YOLO26 (WGISD, then our clips) | v2 | 24.0 |  | 57.9 | 58.9 | 58.8 |
| YOLO26 (WGISD, then our clips) | v3 | 25.8 |  | 57.1 | 58.0 | 58.2 |
| YOLO11 (WGISD, then our clips) | v3 | 23.0 |  | 57.4 | 58.0 | 58.2 |
| Our YOLO | v2 | 22.3 |  | 57.2 | 57.6 | 58.0 |
| YOLO11 (WGISD, then our clips) | v2 | 19.4 |  | 55.7 | 56.0 | 55.9 |
| YOLO26 (WGISD only) | — | 13.5 | 50.9 | 47.8 | 47.6 | 47.7 |
| YOLO26 (WGISD, then our clips) | v1 | 11.5 |  | 41.0 | 40.4 | 40.6 |
| Our YOLO | v1 | 23.1 |  | 40.9 | 40.6 | 40.8 |
| YOLO11 (WGISD, then our clips) | v1 | 10.1 |  | 38.3 | 38.1 | 38.7 |
| YOLO11 (WGISD only) | — | 10.8 |  | 31.6 | 31.7 | 31.9 |
| YOLOE text prompt | — | 0.1 | 2.7 | 2.6 | 2.6 | 2.6 |
| No detector (text prompt) |  |  |  | 59.2 | 61.8 | 62.5 |

<!-- end of table -->

![F1 of each detector alone and in front of each SAM model, as a grid of numbers](figures/detectors.png)

## Prompted models (SAM 2.1 given a person's box or click)

<!-- table: prompted -->

| Model | Round | Prompt | J&F | J | F |
| --- | --- | --- | --- | --- | --- |
| SAM 2.1 base_plus, pretrained | — | box | 81.6 | 74.9 | 88.3 |
| SAM 2.1 base_plus, fine-tuned on our clips | v1 | box | 79.4 | 72.1 | 86.6 |
| SAM 2.1 base_plus, fine-tuned on our clips | v2 | box | 78.6 | 71.3 | 85.9 |
| SAM 2.1 base_plus, fine-tuned on our clips | v3 | box | 78.5 | 71.2 | 85.8 |
| SAM 2.1 base_plus, fine-tuned on our clips | v3 | click | 69.3 | 60.4 | 78.2 |
| SAM 2.1 base_plus, fine-tuned on our clips | v2 | click | 69.0 | 60.2 | 77.8 |
| SAM 2.1 base_plus, fine-tuned on our clips | v1 | click | 67.2 | 58.4 | 75.9 |
| SAM 2.1 base_plus, pretrained | — | click | 57.6 | 48.4 | 66.8 |

<!-- end of table -->

**J&F** (0–100) is the average of **J**, how much each mask overlaps the labelled mask, and **F**, how closely its outline follows the labelled outline. Higher is better.

![J&F, J and F of SAM 2.1 given a box or one click, pretrained and fine-tuned in each round](figures/prompted.png)

## The three training rounds

All three rounds are scored on the same 33 val clips. What changed between them is the training clips:

| | `v1` | `v2` | `v3` |
| --- | --- | --- | --- |
| Labelled training clips | 1 | 32, from 11 videos | 82, from 25 videos |
| What SAM 3 and SAM 3.1 trained on | 8 frames, 315 cluster outlines | 256 frames, 3,409 cluster outlines | 656 frames, 6,325 cluster outlines |
| Cluster outlines per training frame | 39 | 13 | 10 |
| Training clips without a labelled cluster | 0 | 13 | 31 |

Each model in the three rounds. A chain has both of its models from the same round.

<!-- table: rounds -->

| Model | F1 `v1` | F1 `v2` | F1 `v3` | Precision % `v1` → `v2` → `v3` | Recall % `v1` → `v2` → `v3` | Count bias / frame `v1` → `v2` → `v3` |
| --- | --- | --- | --- | --- | --- | --- |
| SAM 3, text prompt | 59.2 | 61.8 | 62.5 | 63.7 → 73.5 → 74.6 | 55.3 → 53.3 → 53.7 | −2.4 → −5.0 → −5.1 |
| Our YOLO → SAM 3 | 40.9 | 57.6 | 59.0 | 40.6 → 65.6 → 63.4 | 41.1 → 51.3 → 55.1 | +0.2 → −4.0 → −2.4 |
| SAM 3.1, text prompt | 54.0 | 56.7 | 58.8 | 61.8 → 75.4 → 77.4 | 48.0 → 45.5 → 47.3 | −4.0 → −7.2 → −7.0 |
| YOLO26 (WGISD, then our clips) → SAM 3 | 41.0 | 58.9 | 58.2 | 44.9 → 65.8 → 58.8 | 37.7 → 53.2 → 57.7 | −2.9 → −3.5 → −0.4 |
| YOLO11 (WGISD, then our clips) → SAM 3 | 38.3 | 56.0 | 58.2 | 49.1 → 61.5 → 59.9 | 31.4 → 51.4 → 56.6 | −6.5 → −3.0 → −1.0 |
| YOLO26 (WGISD, then our clips) alone | 11.5 | 24.0 | 25.8 | 67.4 → 82.6 → 78.5 | 6.3 → 14.1 → 15.4 | −16.4 → −15.0 → −14.6 |
| Our YOLO alone | 23.1 | 22.3 | 24.7 | 67.0 → 84.1 → 81.9 | 14.0 → 12.9 → 14.6 | −14.4 → −15.4 → −14.9 |
| YOLO11 (WGISD, then our clips) alone | 10.1 | 19.4 | 23.0 | 66.1 → 82.7 → 76.4 | 5.5 → 11.0 → 13.6 | −16.6 → −15.7 → −14.9 |

<!-- end of table -->

![F1, precision and recall of each model in each of the three training rounds](figures/rounds.png)

SAM 2.1 with a person's prompt (J&F): box 79.4 → 78.6 → 78.5, click 67.2 → 69.0 → 69.3.

- **From 1 training clip to 32, the detectors learned our footage.** Each YOLO in front of SAM 3 gained 17 to 18 F1 points from `v1` to `v2`, with precision up 12 to 25 points and recall up 10 to 20. The gain is the detector's: a detector of one round scores within about a point in front of SAM 3 of any round ([the grid above](#which-yolo-works-best-in-front-of-fine-tuned-sam-3)).
- **From 32 clips to 82, the detectors mark more.** In front of SAM 3, a `v3` detector finds 4 to 5 points more of the labelled clusters than its `v2` version and is 2 to 7 points less precise, so F1 moves little either way (+1.4, −0.7, +2.2). Per frame, YOLO26 → SAM 3 went from 14.7 marks to 17.8: 0.8 more real clusters and 2.3 more wrong marks. Its count came closer for it, from 3.5 short per frame to 0.4 short.
- **SAM 3's text prompt gained 2.6 points in `v2` and 0.7 in `v3`.** The second step is too small for 33 clips to confirm. SAM 3.1 gained 2.7 and 2.1.
- **SAM 2.1 with a person's prompt hardly moved after `v1`.** Over the two later rounds its box prompt lost 0.9 points and its click gained 2.1.

### What happened to SAM 3 in round `v2`

Round `v2` is where SAM 3 began to find fewer clusters, and round `v3` has not changed that.

| SAM 3, text prompt | `v1` | `v2` | `v3` |
| --- | --- | --- | --- |
| Marks per frame on a labelled cluster | 10.0 | 9.7 | 9.7 |
| Marks per frame on no labelled cluster | 5.7 | 3.5 | 3.3 |
| Count bias per frame | −2.4 | −5.0 | −5.1 |
| Tracks over the 33 clips (1,050 labelled) | 1,176 | 904 | 882 |
| Recall on the first 12 val clips | 62.1% | 58.7% | 61.0% |
| Recall on the 21 clips added since | 46.1% | 46.0% | 44.0% |

- **`v2` got careful.** It dropped 2.2 wrong marks per frame, and about a third of a real cluster with them. Precision rose from 63.7% to 73.5%, which is why F1 went up, and recall fell from 55.3% to 53.3%. For counting that is a step back: `v1` came in 2.4 clusters short per frame and `v2` 5.0.
- **`v3` kept that behaviour.** With 82 training clips it marks as many clusters per frame as `v2` and counts 5.1 short. On the first 12 val clips, the crowded rows, it gets back most of the recall `v2` lost, at `v2`'s precision (85%). On the 21 sparser clips it finds a little less than `v2`.
- **A likely reason is in the training clips.** Each round's training frames show fewer clusters than the last: 39 outlines per frame, then 13, then 10, where the val frames have 18. In `v2`, 13 of the 32 training clips have no labelled cluster, and in `v3`, 31 of the 82. A model trained on many sparse and empty frames can learn to mark less. If clusters are visible in clips that are labelled as empty, the model is also taught to leave real clusters unmarked, so those 31 clips are worth looking at before another round. This has not been tested.
- **The training fault of round `v2` is not the reason.** The first `v2` fine-tuning of SAM 3 stopped after 15 of its 20 epochs, and SAM 3.1's after 18, when a loss in Meta's training code gave gradients that were not finite. With that corrected ([`../sam3_pipeline/meta_trainer.py`](../sam3_pipeline/meta_trainer.py)), both models were trained again from Meta's release for the full 20 epochs, and those are the `v2` models in every table here. The model from the training that stopped already marked like them: on the 12 val clips of that time it had a precision of 83.7% and a recall of 57.7%, where `v1` had 74.2% and 62.1% and the full training has 85.3% and 58.7%. Round `v3` was trained with the correction from the start.
- **SAM 3.1 shows the same drop in `v2`.** Its recall fell from 48.0% to 45.5%, and its count went from 4.0 short per frame to 7.2 short. In `v3` its recall came most of the way back (47.3%) and its count did not (7.0 short).
- The numbers for the first 12 and the 21 added clips come from `leaderboard_val_details.csv`, the table's counts per clip and frame on the HPCC. Those of the training that stopped are from the leaderboard of 27 November, which is on no release.

## What the results say

1. **Fine-tuning SAM 3 on our footage is the biggest single gain.** F1 rose from 42.6 as released to 59.2 after one training clip and to 62.5 after 82. Recall nearly doubled, from 29.4% to 53.7%, at about the same precision (77.3% and 74.6%). SAM 3.1 gains nearly as much, from 40.4 to 58.8, and stays 4 to 5 points behind SAM 3 in every round.
2. **More labelled clips helped the detectors far more than SAM 3.** From 1 training clip to 82, a YOLO in front of SAM 3 gained 17 to 20 points and SAM 3's text prompt 3.3. Most of both gains came with the first 32 clips.
3. **SAM 3's own text prompt beats every detector in front of it.** The best chain, our YOLO → SAM 3 of round `v3`, is 3.5 points behind (59.0 against 62.5). A `v3` detector in front finds slightly more clusters per frame, 10.0 to 10.5 against 9.7, and adds 2.5 to 4.0 wrong marks.
4. **Counts run low, and the models that count closest get there with more wrong marks.** The labels average 18.1 clusters per frame. Fine-tuned SAM 3 `v3` counts 5.1 short and is off by 6.5 in an average frame. The `v3` detectors in front of SAM 3 count 0.4 to 2.4 short and are off by 4.3 to 4.9, the smallest count errors in the table. But 37% to 41% of their marks match no labelled cluster, so part of that close count is wrong marks standing in for missed clusters.
5. **A YOLO detector alone is not enough.** Trained on our clips it is precise (76% to 82% in `v3`) but marks only 14% to 15% of the clusters in a frame, and counts about 15 short. With SAM 3 following its boxes, the same YOLO26 has a recall of 57.7% against 15.4%.
6. **Detectors trained only on WGISD don't transfer to this vineyard.** They find 6% to 7% of the clusters, and YOLOE asked by text finds almost none.
7. **With a person's box, pretrained SAM 2.1 needs no fine-tuning.** It scores J&F 81.6, and every fine-tuned round is 2 to 3 points lower. Fine-tuning helps the one-click prompt: 57.6 pretrained, 69.3 in `v3`.

## Things to keep in mind

- **The test is still small:** 33 clips and 1,050 clusters. A gap of a point or two between two rows isn't a real ranking. Gaps of ten points or more, like fine-tuned against as-released SAM 3, are convincing.
- **A mark counts as wrong when it matches no labelled cluster.** A real cluster that nobody labelled counts against the model that found it, and on the eight val clips without a labelled cluster every mark counts as wrong.
- **The SAM 2.1 box rows read high.** 25 of the 33 val clips were labelled with SAM 2.1's help, so SAM 2.1 is partly being compared with its own outlines.
- **The YOLO models trained on our clips are slightly favoured.** Their training picked its best epoch by scoring on these same val clips.
- **SAM 3.1 `v1` reads slightly low.** SAM 3.1 follows at most 64 clusters at a time in a clip. The `v1` model reached that limit on 18 of the 528 frames, in 7 clips, and left new clusters out there. The `v2` and `v3` models never reached it.
- **These are counts per frame, not per vine row.** Whole-video counts are the other result of the workflow, `data/results/cluster_counts_by_video.csv` ([`../README.md`](../README.md), step 5).
- **Speed is left out.** The CSV's `sec / frame` for the SAM 3 and SAM 3.1 rows only times reading masks saved earlier.

## Where the numbers come from

The scores are in [`leaderboard_val.csv`](leaderboard_val.csv) in this folder and on the [`grapes_v3` release](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v3). On the HPCC the same table is `data/results/leaderboard_val.csv`, and `leaderboard_val_details.csv` beside it has the counts per clip and frame. The tables of the earlier rounds, each scored on the val clips of its time, are on their releases: 12 clips on [`grapes_v2`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v2), 5 on [`grapes_v1`](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v1).

- **Making the figures and the tables again:** [`README.md`](README.md) in this folder.
- **Scoring the models again:** [`../sam2_pipeline/README.md`, step 4](../sam2_pipeline/README.md#4-the-leaderboard). It needs the val clips and their labels, which aren't in this repository ([`../data/README.md`](../data/README.md)).
- **Adding a SAM 3 or SAM 3.1 model to the table:** its guide ([`../sam3_pipeline/README.md`](../sam3_pipeline/README.md), [`../sam3_1_pipeline/README.md`](../sam3_1_pipeline/README.md)) first writes the model's masks for the val clips, then runs the same step.
- **Getting the fine-tuned SAM 3 models:** each round's model is on that round's release (`grapes_v3`, `grapes_v2`, `grapes_v1`), in two parts. [`../sam3_pipeline/model/README.md`](../sam3_pipeline/model/README.md#using-a-shared-model) has the block that downloads, joins and checks one. The `v3` SAM 3.1 model is on the `grapes_v3` release too ([`../sam3_1_pipeline/model/README.md`](../sam3_1_pipeline/model/README.md)). They are shared under Meta's SAM License, which is on each release as `SAM_LICENSE.txt`.
- When the val labels change, the leaderboard drops its earlier rows, so every row in the file is scored on the same clips and labels.

<details>
<summary>Row names in the CSV</summary>

| On this page | Name in the CSV |
| --- | --- |
| SAM 3, fine-tuned | `SAM 3 · text 'grape cluster' → fine-tuned on our clips (grapes_v3)`, and `(grapes_v2)`, `(grapes_v1)` for the earlier rounds |
| SAM 3.1, fine-tuned | `SAM 3.1 · text 'grape cluster' → fine-tuned on our clips (grapes_v3)` |
| SAM 3 / SAM 3.1, as released | `SAM 3 · text 'grape cluster' · zero-shot`, `SAM 3.1 · text 'grape cluster' · zero-shot` |
| A detector → fine-tuned SAM 3 | `yolo26_grapes_v3 → SAM 3 · fine-tuned (grapes_v3)`: the detector's run name, then the SAM 3 round. `yolo_grapes_…` is our YOLO, plain `yolo26` / `yolo11` are the WGISD-only detectors, and `yoloe-26m-seg 'grape cluster'` is YOLOE |
| YOLO26 (WGISD only) → pretrained SAM 2.1 base_plus | `yolo26 · trained on WGISD → SAM 2.1 base_plus pretrained` |
| Our YOLO alone | `yolo26n-seg · pretrained → fine-tuned on our clips (yolo_grapes_v3)` |
| YOLO26 / YOLO11 (WGISD, then our clips) alone | `yolo26 · WGISD → fine-tuned on our clips (yolo26_grapes_v3)`, `yolo11 · WGISD → fine-tuned on our clips (yolo11_grapes_v3)` |
| YOLO26 / YOLO11 (WGISD only) alone | `yolo26 · trained on WGISD`, `yolo11 · trained on WGISD` |
| YOLOE text prompt | `YOLOE-26m 'grape cluster' · zero-shot`, `YOLOE-26m 'grape cluster' → SAM 2.1 base_plus pretrained` |
| SAM 2.1, pretrained (box / click) | `SAM 2.1 base_plus · pretrained · box` / `· click` |
| SAM 2.1, fine-tuned (box / click) | `SAM 2.1 base_plus · fine-tuned on our clips (grapes_v3) · box` / `· click` |

Other columns in the CSV:

- `J&F (DAVIS)`: J&F computed the way the DAVIS video benchmark does it.
- `IoU on prompt frame`: mask overlap on the frame where the person gave the prompt.
- `mask IoU (matched)`: how well the masks of correctly found clusters overlap the labels.
- `objects / frame (truth)`: labelled clusters per frame (18.1).
- `sec / frame`: see "Speed is left out" above.
- `data`: a fingerprint of the val clips and labels, the same for every row.

</details>
