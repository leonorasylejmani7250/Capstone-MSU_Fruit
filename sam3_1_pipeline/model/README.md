# sam3_1_pipeline/model — SAM 3.1 weights

`run.py` uses the newest `.pt` in this folder, else it lets Meta's package download the release. `.pt` files here are ignored by git (3 GB each).

## Meta's release

Gated: request access at [facebook/sam3.1](https://huggingface.co/facebook/sam3.1), wait for the approval, then once on the machine that runs the pipeline: [`../../hpcc/README.md`](../../hpcc/README.md), step 1, has the blocks for the HPCC; [`../README.md`](../README.md), "On another computer", for any other machine. The file is `sam3.1_multiplex.pt`.

## Fine-tuned on our clips

`python finetune.py --run <run>` writes `sam3_1_<run>.pt` here with a `.json` recipe (what it started from, the dataset, the settings). To share one, add it to its round's release, from the computer that trained it. The release is made when the round's results page is published ([`../../results/README.md`](../../results/README.md), "After a new leaderboard"). GitHub takes files up to 2 GiB, so the model goes up in parts, together with a checksum, its `.json` recipe and Meta's licence, which has to go with every shared copy. With the run's name in place of `grapes_v1` in every line:

```bash
cd ~/Capstone-MSU_Fruit/sam3_1_pipeline/model
source ../../results/hpcc/activate.sh
sha256sum sam3_1_grapes_v1.pt > sam3_1_grapes_v1.pt.sha256
split -b 1900M sam3_1_grapes_v1.pt sam3_1_grapes_v1.pt.part-
curl -sL -o SAM_LICENSE.txt https://raw.githubusercontent.com/facebookresearch/sam3/main/LICENSE
gh release upload grapes_v1 SAM_LICENSE.txt --clobber
gh release upload grapes_v1 sam3_1_grapes_v1.pt.part-* sam3_1_grapes_v1.pt.sha256 sam3_1_grapes_v1.json
```

A few minutes for the 3 to 4 GB. It ends with `Successfully uploaded 4 assets to grapes_v1`. A model file the release already has is not replaced: the last command stops and names it. Then put the link in the table and remove the parts:

```bash
cd ~/Capstone-MSU_Fruit/sam3_1_pipeline/model
rm sam3_1_grapes_v1.pt.part-*
```

To use a shared one, download its parts into this folder and join them: [`../../sam3_pipeline/model/README.md`](../../sam3_pipeline/model/README.md#using-a-shared-model) has the block, with `sam3_1` in place of `sam3` in the file names.

| File | Started from | Trained on | Leaderboard F1 (release → fine-tuned) | Download |
|---|---|---|---|---|
| `sam3_1_grapes_v3.pt` | Meta's `sam3.1_multiplex.pt` | 82 labelled clips (656 frames, 6,325 clusters), 20 epochs, 2 Dec 2026 | 40.4 → 58.8 on 33 val clips | [grapes_v3](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v3) |
