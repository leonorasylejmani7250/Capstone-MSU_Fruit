## 3. Optional: a head start
A detector can box the clusters first, so that you only correct. It fills **only the clips that have no labels yet**: drafts and clips marked done stay exactly as they are. A drafted clip is not used until you have checked it on the screen and marked it done.

To use it, change `DRAFT = False` to `DRAFT = True` and run the cell. It prints a progress bar and, at its end, how many clips it drafted. `DETECTOR` is the model that finds the clusters: our YOLO26, or a detector fine-tuned on our clips, such as `runs/yolo26_grapes_v1/weights/best.pt`.
