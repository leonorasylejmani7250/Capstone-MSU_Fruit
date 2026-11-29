# sam2_pipeline/model — the fine-tuned SAM 2.1 the team ships

`python fruit.py video` uses the newest `sam2.1_*.pt` here by default, and `python fruit.py evaluate` scores every `.pt` here automatically.

## Putting a model here

1. Label clips ([`../../LABELLING.md`](../../LABELLING.md)).
2. Fine-tune ([`../README.md`](../README.md), step 3, or Step 5 of the notebook in Colab). The weights land in `data/models/sam2.1_base_plus_grapes_v1.pt` with a `.json` recipe.
3. The leaderboard ([`../README.md`](../README.md), step 4). Ship it only if it beats pretrained SAM 2.1 on the held-out clips.
4. Copy the `.pt` and `.json` here and fill in the table below.

## Sharing it

A SAM 2.1 checkpoint is 150–320 MB, over GitHub's 100 MB limit, so `.pt` files here are ignored by git. Add it to its round's release instead, from the computer that trained it. The release is made when the round's results page is published ([`../../results/README.md`](../../results/README.md), "After a new leaderboard"). With the run's name in place of `grapes_v1` in every line:

```bash
cd ~/Capstone-MSU_Fruit/sam2_pipeline/model
source ../../results/hpcc/activate.sh
gh release upload grapes_v1 sam2.1_base_plus_grapes_v1.pt sam2.1_base_plus_grapes_v1.json
```

It ends with `Successfully uploaded 2 assets to grapes_v1`. Then put the link in the table. To use a shared one, download it from the release page into this folder.

## Models

| File | Trained on | Steps · size | J&F on the val clips (pretrained → fine-tuned) | Download |
|---|---|---|---|---|
| — | — | — | — | — |
