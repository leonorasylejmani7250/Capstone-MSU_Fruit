# Step 3 (optional): let a detector draft the clips that have no labels yet.
DRAFT = False
DETECTOR = "yolo26_pipeline/model/best.pt"

if DRAFT:
    # the detector finds the clusters on every fourth frame, SAM 2.1 outlines and
    # follows them
    F.draft_labels(F.DetectThenSAM2(F.UltralyticsModel(DETECTOR), every=4))
