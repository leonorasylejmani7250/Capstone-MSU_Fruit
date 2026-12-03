# Labelling guide

You draw one box around each grape cluster, once. SAM 2.1 turns the box into an outline and follows the cluster through the clip. You check every frame and fix what is wrong. Labelled clips are what every model is fine-tuned on and scored against.

## The rule

A cluster is what the vine carries when the video was shot: early in the season a flower cluster, a small bumpy green bunch on a young shoot; later a bunch of grapes.

1. One cluster, one box. Two clusters that touch are two if you can tell them apart. A cluster cut in two by a leaf, a shoot or a wire is one.
2. Label every cluster on the row in front of the camera, also the small and the half-hidden ones. Leave out the rows behind it.
3. A cluster keeps its outline and its number through the whole clip. If an outline jumps to another cluster, fix it.

## Open the labelling screen

On the MSU HPCC, after `bash hpcc/setup.sh` ([hpcc/README.md](hpcc/README.md)) and with the video cut into clips ([data/README.md](data/README.md#video-from-sharepoint), "Video from SharePoint", step 3):

1. <https://ondemand.hpcc.msu.edu> ▸ *Interactive Apps* ▸ *Jupyter*. In the form: 3 hours (a session of under four hours starts much sooner), 4 cores, 16 GB of memory, Jupyter Lab ticked; Jupyter location *Conda Environment using Miniforge3 module*, with the environment `~/envs/fruit_sam2`; *Use GPUs* ticked, *Number of GPUs* 1, *GPU type* `h200`, `a100` or `l40s`. *Launch*, then *Connect* when the session is running. When its hours are up, start another: the labelling screen saves every change at once.
2. Open `Capstone-MSU_Fruit/sam2_pipeline/label.ipynb` and choose *Run ▸ Run All Cells*. There is nothing to set: it opens the clips in the clone's `data/` folder, which on the HPCC are the team's shared clips, and its first cell prints where they are. Under *2. What is left* it shows how many clips are still to do, drafted and done. The labelling screen opens under *4. Label*, on the first clip that is not done.

The notebook cuts no clips and moves none between `train` and `val`. A clip that is labelled changes only when you change it on the screen.

On a laptop the same notebook works on the clips in the clone's `data/dataset/` ([sam2_pipeline/INSTALL.md](sam2_pipeline/INSTALL.md)). In Colab, labelling is Step 3 of the pipeline notebook, `sam2_pipeline/notebooks/MSU_FRUIT_SAM2_pipeline.ipynb`.

## Label a clip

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

## How many

The `val` clips first (they are at the top of the menu): at least 8, from at least 2 videos. Every model is scored on them. Then as many `train` clips as you can.

How many clips are done, in a terminal on a development node ([hpcc/README.md](hpcc/README.md), "Log in"):

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline
source hpcc/activate.sh
python fruit.py status
```

## A head start

When a model already finds the clusters in this footage ([sam2_pipeline/README.md](sam2_pipeline/README.md), step 6, shows its boxes on them), let it draft the labels. In the notebook, under *3. Optional: a head start*, change `DRAFT = False` to `DRAFT = True` and run the cell: the model boxes the clusters in every clip that has no labels yet. Drafts and clips marked done stay as they are, and so does a clip that someone begins to label while the model is at work. Then open each drafted clip on the screen, add the clusters it missed, fix the wrong ones and mark it done.

Footage no model has learned, such as early-season video, has no head start at first. Label the val clips and a first batch of train clips by hand and fine-tune (next section). Then set `DETECTOR` in the same cell to the fine-tuned detector, `runs/yolo26_grapes_v1/weights/best.pt`, and let it draft the rest.

## Then

Fine-tune every model on the labelled clips and score them all ([hpcc/README.md](hpcc/README.md), step 4):

```bash
cd ~/Capstone-MSU_Fruit
bash hpcc/run_all.sh grapes_v1
```

Labelling pauses while a round runs, until its leaderboard is written: each model trains on the clips that are done when its own job starts, and a `val` clip marked done in between drops the rows scored so far.
