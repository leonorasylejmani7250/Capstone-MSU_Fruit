# Results: how well each model finds grape clusters

**Short version:** SAM 3 fine-tuned on our labelled clips is the best model that works without a person, at F1 69.6, up from 54.4 for SAM 3 as Meta released it. A YOLO detector in front of fine-tuned SAM 3 comes within two points of that (67.6). The second training round (`v2`, 32 labelled clips where `v1` had 1) made every automatic model more precise and lifted the YOLO detectors in front of SAM 3 by 12 to 14 points. Even the best model finds only about 60% of the grape clusters in any one frame, and almost every automatic model counts too few.

The numbers come from [`leaderboard_val.csv`](leaderboard_val.csv) in this folder, the table of training round `grapes_v2` (November 2026). The same file is on the [`grapes_v2` release](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v2). [`make_figures.py`](make_figures.py) draws the figures from it and [`make_tables.py`](make_tables.py) writes the tables. The text is written by hand, so a new training round needs an update here ([`README.md`](README.md)).

## The test

- **12 val clips held out from training:** 192 frames, 522 labelled grape clusters, about 29 per frame. They come from three videos that no model was trained on.
- Every model is scored on the same clips and labels.
- **Two training rounds are in the tables.** `v1` models were trained on the one training clip labelled by mid-November, `v2` models on the 32 training clips labelled by late November. Both are scored on the same 12 val clips, and [Round `v1` against round `v2`](#round-v1-against-round-v2) compares them.
- There are two kinds of model, scored on different scales. Don't compare a number in one table with a number in the other.
  - **Automatic:** the model finds the clusters by itself. Counting fruit needs this.
  - **Prompted:** a person marks each cluster on the first frame, with a box or one click, and the model follows it through the clip.

## Automatic models

![F1 of each automatic model, as bars from best to worst, coloured by training round](figures/f1.png)

<!-- table: automatic -->

| Model | Round | F1 | Precision % | Recall % | Clusters found (of 522) | Count error / frame | Count bias / frame |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SAM 3, fine-tuned | v2 | 69.6 | 85.3 | 58.7 | 411 | 9.0 | −8.9 |
| SAM 3, fine-tuned | v1 | 67.6 | 74.2 | 62.1 | 524 | 6.6 | −4.7 |
| YOLO26 (WGISD, then our clips) → fine-tuned SAM 3 | v2 | 67.6 | 75.4 | 61.3 | 468 | 6.8 | −5.3 |
| YOLO11 (WGISD, then our clips) → fine-tuned SAM 3 | v2 | 66.3 | 75.7 | 58.9 | 449 | 6.9 | −6.4 |
| SAM 3.1, fine-tuned | v2 | 65.1 | 84.0 | 53.2 | 323 | 10.5 | −10.5 |
| SAM 3.1, fine-tuned | v1 | 64.8 | 71.8 | 59.1 | 428 | 6.5 | −5.1 |
| Our YOLO → fine-tuned SAM 3 | v2 | 64.8 | 72.7 | 58.4 | 457 | 7.3 | −5.6 |
| YOLO26 (WGISD only) → pretrained SAM 2.1 base_plus | — | 62.3 | 89.0 | 47.9 | 297 | 13.4 | −13.2 |
| SAM 3, as released | — | 54.4 | 80.2 | 41.1 | 294 | 14.0 | −13.9 |
| YOLO26 (WGISD, then our clips) → fine-tuned SAM 3 | v1 | 54.1 | 56.9 | 51.5 | 529 | 9.1 | −2.7 |
| Our YOLO → fine-tuned SAM 3 | v1 | 53.0 | 48.9 | 57.9 | 696 | 13.2 | +5.3 |
| YOLO11 (WGISD, then our clips) → fine-tuned SAM 3 | v1 | 52.1 | 59.7 | 46.3 | 462 | 10.3 | −6.4 |
| SAM 3.1, as released | — | 51.7 | 79.7 | 38.3 | 245 | 14.9 | −14.9 |
| Our YOLO alone | v1 | 34.0 | 72.7 | 22.2 | 644 | 21.0 | −19.9 |
| YOLO26 (WGISD, then our clips) alone | v2 | 33.5 | 87.5 | 20.7 | 449 | 21.9 | −21.8 |
| Our YOLO alone | v2 | 31.5 | 87.6 | 19.2 | 424 | 22.4 | −22.3 |
| YOLO11 (WGISD, then our clips) alone | v2 | 27.4 | 89.4 | 16.2 | 387 | 23.4 | −23.4 |
| YOLO26 (WGISD only) alone | — | 20.9 | 92.3 | 11.8 | 253 | 25.0 | −25.0 |
| YOLO11 (WGISD only) alone | — | 17.7 | 86.6 | 9.9 | 230 | 25.4 | −25.3 |
| YOLO26 (WGISD, then our clips) alone | v1 | 17.5 | 75.8 | 9.9 | 400 | 25.1 | −24.9 |
| YOLO11 (WGISD, then our clips) alone | v1 | 15.5 | 76.5 | 8.6 | 336 | 25.5 | −25.4 |
| YOLOE text prompt → pretrained SAM 2.1 base_plus | — | 4.7 | 82.6 | 2.4 | 12 | 27.8 | −27.8 |
| YOLOE text prompt alone | — | 0.3 | 53.8 | 0.1 | 9 | 28.5 | −28.5 |

<!-- end of table -->

- **Round** is the training round of the model, or of both models in a chain. A dash means the model was not trained on our clips.
- **Our YOLO** is Ultralytics' `yolo26n-seg` trained on our labelled clips (runs `yolo_grapes_v1`, `yolo_grapes_v2`).
- **YOLO26 / YOLO11 (WGISD, then our clips)** were first trained on WGISD, then on our clips (runs `yolo26_grapes_v2`, `yolo11_grapes_v2` and their `v1` versions).
- **A → B** means model A finds the clusters, then B outlines them and follows them through the clip.
- **SAM 3 / SAM 3.1** without a detector are asked for "grape cluster" by text. **YOLOE** is asked the same way.
- **WGISD** is a public grape-image dataset (Embrapa Wine Grape Instance Segmentation Dataset), not our footage.

What the columns mean:

- **F1** (0–100): one score that balances precision and recall. Higher is better.
- **Precision:** of the clusters the model marked, the share that match a labelled cluster.
- **Recall:** of the labelled clusters in each frame, the share the model found.
- **Clusters found:** how many tracks the model produced, next to the 522 labelled ones. It can be more than 522 when a model splits a cluster or marks things that aren't clusters.
- **Count error / frame:** the average gap between the model's count and the labelled count in a frame, whichever way it's off.
- **Count bias / frame:** the same gap keeping its sign, so too many in one frame cancels too few in another. Negative means the model counts too few on average.

### The same columns as pictures

Precision and recall of every model. A model is better the further it sits up and to the right, and the curved lines join the points with the same F1.

![Precision against recall of each automatic model, with lines of equal F1 and an arrow from each model's first round to its second](figures/precision_recall.png)

The same two numbers as clusters in an average frame. The blue bar is what a model finds of the 28.6 labelled clusters, the pale part is what it misses, and the orange bar is its marks that match no labelled cluster.

![For each automatic model, the clusters found, missed and wrongly marked in an average frame](figures/marks_per_frame.png)

The three count columns.

![Count bias per frame, count error per frame and tracks over the clips of each automatic model](figures/counting.png)

## Which YOLO works best in front of fine-tuned SAM 3

F1 of every detector alone and in front of each model that follows its boxes. The last row is SAM 3 finding the clusters itself from the text prompt.

<!-- table: detectors -->

| Detector | Round | Alone | → SAM 2.1 base_plus, pretrained | → SAM 3 `v1` | → SAM 3 `v2` |
| --- | --- | --- | --- | --- | --- |
| YOLO26 (WGISD, then our clips) | v2 | 33.5 |  | 67.3 | 67.6 |
| YOLO11 (WGISD, then our clips) | v2 | 27.4 |  | 66.4 | 66.3 |
| Our YOLO | v2 | 31.5 |  | 64.8 | 64.8 |
| YOLO26 (WGISD only) | — | 20.9 | 62.3 | 59.6 | 59.2 |
| YOLO26 (WGISD, then our clips) | v1 | 17.5 |  | 54.1 | 53.3 |
| Our YOLO | v1 | 34.0 |  | 53.0 | 52.8 |
| YOLO11 (WGISD, then our clips) | v1 | 15.5 |  | 52.1 | 51.9 |
| YOLO11 (WGISD only) | — | 17.7 |  | 47.4 | 47.4 |
| YOLOE text prompt | — | 0.3 | 4.7 | 4.6 | 4.6 |
| No detector (text prompt) |  |  |  | 67.6 | 69.6 |

<!-- end of table -->

![F1 of each detector alone and in front of each SAM model, as a grid of numbers](figures/detectors.png)

## Prompted models (SAM 2.1 given a person's box or click)

<!-- table: prompted -->

| Model | Round | Prompt | J&F | J | F |
| --- | --- | --- | --- | --- | --- |
| SAM 2.1 base_plus, pretrained | — | box | 88.3 | 83.2 | 93.4 |
| SAM 2.1 base_plus, fine-tuned on our clips | v1 | box | 85.9 | 80.2 | 91.7 |
| SAM 2.1 base_plus, fine-tuned on our clips | v2 | box | 85.2 | 79.4 | 91.0 |
| SAM 2.1 base_plus, fine-tuned on our clips | v2 | click | 74.6 | 66.7 | 82.4 |
| SAM 2.1 base_plus, fine-tuned on our clips | v1 | click | 74.0 | 66.1 | 81.8 |
| SAM 2.1 base_plus, pretrained | — | click | 66.8 | 58.3 | 75.4 |

<!-- end of table -->

**J&F** (0–100) is the average of **J**, how much each mask overlaps the labelled mask, and **F**, how closely its outline follows the labelled outline. Higher is better.

![J&F, J and F of SAM 2.1 given a box or one click, pretrained and fine-tuned in each round](figures/prompted.png)

## Round `v1` against round `v2`

Both rounds are scored on the same 12 val clips. What changed between them is the training clips:

| | `v1` | `v2` |
| --- | --- | --- |
| Labelled training clips | 1 | 32, from 11 videos |
| What SAM 3 and SAM 3.1 trained on | 8 frames, 315 cluster outlines | 256 frames, 3,409 cluster outlines |
| Cluster outlines per training frame | 39 | 13 (104 of the 256 frames have none) |

Each model in both rounds. A chain has both of its models from the same round.

<!-- table: rounds -->

| Model | F1 `v1` | F1 `v2` | Change | Precision % `v1` → `v2` | Recall % `v1` → `v2` | Count bias / frame `v1` → `v2` |
| --- | --- | --- | --- | --- | --- | --- |
| SAM 3, text prompt | 67.6 | 69.6 | +2.0 | 74.2 → 85.3 | 62.1 → 58.7 | −4.7 → −8.9 |
| YOLO26 (WGISD, then our clips) → SAM 3 | 54.1 | 67.6 | +13.5 | 56.9 → 75.4 | 51.5 → 61.3 | −2.7 → −5.3 |
| YOLO11 (WGISD, then our clips) → SAM 3 | 52.1 | 66.3 | +14.2 | 59.7 → 75.7 | 46.3 → 58.9 | −6.4 → −6.4 |
| SAM 3.1, text prompt | 64.8 | 65.1 | +0.3 | 71.8 → 84.0 | 59.1 → 53.2 | −5.1 → −10.5 |
| Our YOLO → SAM 3 | 53.0 | 64.8 | +11.8 | 48.9 → 72.7 | 57.9 → 58.4 | +5.3 → −5.6 |
| YOLO26 (WGISD, then our clips) alone | 17.5 | 33.5 | +16.0 | 75.8 → 87.5 | 9.9 → 20.7 | −24.9 → −21.8 |
| Our YOLO alone | 34.0 | 31.5 | −2.5 | 72.7 → 87.6 | 22.2 → 19.2 | −19.9 → −22.3 |
| YOLO11 (WGISD, then our clips) alone | 15.5 | 27.4 | +11.9 | 76.5 → 89.4 | 8.6 → 16.2 | −25.4 → −23.4 |

<!-- end of table -->

![F1, precision and recall of each model in round v1 and in round v2](figures/rounds.png)

SAM 2.1 with a person's prompt (J&F): box 85.9 → 85.2, click 74.0 → 74.6.

- **Every automatic model got more precise.** Precision rose by 11 to 24 points in every row: a larger share of what a `v2` model marks is a labelled cluster.
- **The YOLO detectors in front of SAM 3 gained the most, 12 to 14 points.** The gain comes from the detector's round, not from SAM 3's. In [the table of detectors](#which-yolo-works-best-in-front-of-fine-tuned-sam-3), YOLO26 `v2` scores 67.3 in front of SAM 3 `v1` and 67.6 in front of `v2`; YOLO26 `v1` scores 54.1 and 53.3.
- **SAM 3 gained 2 points and SAM 3.1 next to nothing, but both changed the kind of mistake they make.** An average frame has 28.6 labelled clusters. SAM 3 `v1` marks about 24 things in it: 18 are labelled clusters and 6 aren't. SAM 3 `v2` marks about 20: 17 are and 3 aren't. The second round removed half of the wrong marks and lost one real cluster per frame.
- **`v1` counts closer to the labels, mostly because its errors cancel.** SAM 3 `v1` comes in 4.7 clusters short per frame and `v2` 8.9. Over whole clips, `v1` produced 524 tracks for the 522 labelled clusters and `v2` 411. But of the 4 more marks per frame that `v1` makes, 3 match no labelled cluster.
- **Our YOLO alone is the one model that scored lower** (34.0 → 31.5). It marks less, and what it marks is right more often (precision 72.7% → 87.6%). In front of SAM 3 that pays off: SAM 3 follows every box through the clip, wrong ones too, and the pair gained 11.8 points.
- **SAM 2.1 didn't change.** The differences are under a point in both rows.
- **A likely reason SAM 3 and SAM 3.1 find fewer clusters in `v2`:** their training frames show far fewer labelled clusters than the val frames, 13 a frame against 28.6, and 13 of the 32 training clips have none at all. The 8 frames `v1` trained on are crowded, 39 a frame. If clusters are visible in those 13 clips, `v2` was taught to leave real clusters unmarked.

## What the results say

1. **Fine-tuning SAM 3 on our footage pays off.** It took SAM 3 from F1 54.4 as released to 67.6 (`v1`) and 69.6 (`v2`), the best of any automatic model. SAM 3.1 gains about as much (51.7 → 64.8 and 65.1) and stays 2.8 to 4.5 points behind SAM 3.
2. **The best YOLO in front of SAM 3 is YOLO26 (WGISD, then our clips), round `v2`.** It scores 67.6 in front of SAM 3 `v2`, 2 points behind SAM 3's own text prompt (69.6). YOLO11 and our YOLO are one to three points behind YOLO26. A 2-point gap is at the edge of what 12 clips can tell apart.
3. **Almost every automatic model counts too few clusters.** The labels average 28.6 clusters per frame. The four best rows are 5 to 9 short. The only models that count too many are our YOLO `v1` in front of SAM 3 (about 5 over), and half of what they mark isn't a labelled cluster.
4. **A detector alone finds few clusters; SAM 3 behind it finds three times as many.** YOLO26 `v2` alone finds 21% of the clusters per frame (F1 33.5). With SAM 3 behind it, recall is 61% (F1 67.6): SAM 3 follows each cluster the detector found into the frames where the detector missed it.
5. **Training on public data alone doesn't carry over to this footage.** YOLO trained only on WGISD finds 10–12% of the clusters per frame (F1 17.7–20.9). YOLOE, asked for "grape cluster" by text, finds almost nothing (F1 0.3).
6. **Given a box per cluster, pretrained SAM 2.1 does best.** It scores J&F 88.3, and fine-tuning lowered that slightly (85.9, then 85.2). Given one click per cluster, fine-tuning helped (66.8 → 74.0 → 74.6).

## Things to keep in mind

- **The test is still small:** 12 clips and 522 clusters. A gap of a point or two between two rows isn't a real ranking. Gaps of ten points or more, like fine-tuned against as-released SAM 3, are convincing.
- **A mark counts as wrong when it matches no labelled cluster.** A real cluster that nobody labelled counts against the model that found it.
- **13 of the 32 training clips have no labelled clusters.** Whether those views really show none is worth checking with whoever labelled them, before the next round.
- **The SAM 2.1 box rows read high.** 11 of the 12 val clips were labelled with SAM 2.1's help, so SAM 2.1 is partly being compared with its own outlines.
- **The YOLO models trained on our clips are slightly favoured.** Their training picked its best epoch by scoring on these same val clips.
- **These are counts per frame, not per vine row.** Whole-video counts are the other result of the workflow, `data/results/cluster_counts_by_video.csv` ([`../README.md`](../README.md), step 5).
- **Speed is left out.** The CSV's `sec / frame` for the SAM 3 and SAM 3.1 rows only times reading masks saved earlier.

## Where the numbers come from

The scores are in [`leaderboard_val.csv`](leaderboard_val.csv) in this folder and on the [`grapes_v2` release](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v2). On the HPCC the same table is `data/results/leaderboard_val.csv`, and `leaderboard_val_details.csv` beside it has the counts per clip and frame. The first round's table, scored on its 5 val clips, is on the [`grapes_v1` release](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v1).

- **Making the figures and the tables again:** [`README.md`](README.md) in this folder.
- **Scoring the models again:** [`../sam2_pipeline/README.md`, step 4](../sam2_pipeline/README.md#4-the-leaderboard). It needs the val clips and their labels, which aren't in this repository ([`../data/README.md`](../data/README.md)).
- **Adding a SAM 3 or SAM 3.1 model to the table:** its guide ([`../sam3_pipeline/README.md`](../sam3_pipeline/README.md), [`../sam3_1_pipeline/README.md`](../sam3_1_pipeline/README.md)) first writes the model's masks for the val clips, then runs the same step.
- **Getting the fine-tuned SAM 3 models:** the `v2` model is on the `grapes_v2` release and the `v1` model on the `grapes_v1` release, each in two parts. [`../sam3_pipeline/model/README.md`](../sam3_pipeline/model/README.md#using-a-shared-model) has the block that downloads, joins and checks them. They are shared under Meta's SAM License, which is on each release as `SAM_LICENSE.txt`.
- When the val labels change, the leaderboard drops its earlier rows, so every row in the file is scored on the same clips and labels.

<details>
<summary>Row names in the CSV</summary>

| On this page | Name in the CSV |
| --- | --- |
| SAM 3, fine-tuned | `SAM 3 · text 'grape cluster' → fine-tuned on our clips (grapes_v2)`; `(grapes_v1)` for round `v1` |
| SAM 3.1, fine-tuned | `SAM 3.1 · text 'grape cluster' → fine-tuned on our clips (grapes_v2)` |
| SAM 3 / SAM 3.1, as released | `SAM 3 · text 'grape cluster' · zero-shot`, `SAM 3.1 · text 'grape cluster' · zero-shot` |
| A detector → fine-tuned SAM 3 | `yolo26_grapes_v2 → SAM 3 · fine-tuned (grapes_v2)`: the detector's run name, then the SAM 3 round. `yolo_grapes_…` is our YOLO, plain `yolo26` / `yolo11` are the WGISD-only detectors, and `yoloe-26m-seg 'grape cluster'` is YOLOE |
| YOLO26 (WGISD only) → pretrained SAM 2.1 base_plus | `yolo26 · trained on WGISD → SAM 2.1 base_plus pretrained` |
| Our YOLO alone | `yolo26n-seg · pretrained → fine-tuned on our clips (yolo_grapes_v2)` |
| YOLO26 / YOLO11 (WGISD, then our clips) alone | `yolo26 · WGISD → fine-tuned on our clips (yolo26_grapes_v2)`, `yolo11 · WGISD → fine-tuned on our clips (yolo11_grapes_v2)` |
| YOLO26 / YOLO11 (WGISD only) alone | `yolo26 · trained on WGISD`, `yolo11 · trained on WGISD` |
| YOLOE text prompt | `YOLOE-26m 'grape cluster' · zero-shot`, `YOLOE-26m 'grape cluster' → SAM 2.1 base_plus pretrained` |
| SAM 2.1, pretrained (box / click) | `SAM 2.1 base_plus · pretrained · box` / `· click` |
| SAM 2.1, fine-tuned (box / click) | `SAM 2.1 base_plus · fine-tuned on our clips (grapes_v2) · box` / `· click` |

Other columns in the CSV:

- `J&F (DAVIS)`: J&F computed the way the DAVIS video benchmark does it.
- `IoU on prompt frame`: mask overlap on the frame where the person gave the prompt.
- `mask IoU (matched)`: how well the masks of correctly found clusters overlap the labels.
- `objects / frame (truth)`: labelled clusters per frame (28.6).
- `sec / frame`: see "Speed is left out" above.
- `data`: a fingerprint of the val clips and labels. It's the same (`4c2eb7b4`) for every row.

</details>
