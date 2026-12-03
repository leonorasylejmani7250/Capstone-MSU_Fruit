# sam3_pipeline/model — SAM 3 weights

`run.py` uses the newest `.pt` in this folder, else it lets Meta's package download the release. `.pt` files here are ignored by git (3 GB each).

## Meta's release

Gated: request access at [facebook/sam3](https://huggingface.co/facebook/sam3), wait for the approval, then once on the machine that runs the pipeline: [`../../hpcc/README.md`](../../hpcc/README.md), step 1, has the blocks for the HPCC; [`../README.md`](../README.md), "On another computer", for any other machine. The file is `sam3.pt`.

## Fine-tuned on our clips

`python finetune.py --run <run>` writes `sam3_<run>.pt` here with a `.json` recipe (what it started from, the dataset, the settings). To share one, add it to its round's release, from the computer that trained it. The release is made when the round's results page is published ([`../../results/README.md`](../../results/README.md), "After a new leaderboard"). GitHub takes files up to 2 GiB, so the model goes up in parts, together with a checksum, its `.json` recipe and Meta's licence, which has to go with every shared copy. With the run's name in place of `grapes_v1` in every line:

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline/model
source ../../results/hpcc/activate.sh
sha256sum sam3_grapes_v1.pt > sam3_grapes_v1.pt.sha256
split -b 1900M sam3_grapes_v1.pt sam3_grapes_v1.pt.part-
curl -sL -o SAM_LICENSE.txt https://raw.githubusercontent.com/facebookresearch/sam3/main/LICENSE
gh release upload grapes_v1 SAM_LICENSE.txt --clobber
gh release upload grapes_v1 sam3_grapes_v1.pt.part-* sam3_grapes_v1.pt.sha256 sam3_grapes_v1.json
```

A few minutes for the 3 to 4 GB. It ends with `Successfully uploaded 4 assets to grapes_v1`. A model file the release already has is not replaced: the last command stops and names it. Then put the link in the table and remove the parts:

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline/model
rm sam3_grapes_v1.pt.part-*
```

| File | Started from | Trained on | Leaderboard F1 (release → fine-tuned) | Download |
|---|---|---|---|---|
| `sam3_grapes_v3.pt` | Meta's `sam3.pt` | 82 labelled clips (656 frames, 6,325 clusters), 20 epochs, 2 Dec 2026 | 42.6 → 62.5 on 33 val clips | [grapes_v3](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v3) |
| `sam3_grapes_v2.pt` | Meta's `sam3.pt` | 32 labelled clips (256 frames, 3,409 clusters), 20 epochs, 28 Nov 2026 | 54.4 → 69.6 on 12 val clips; 42.6 → 61.8 on the 33 val clips of `grapes_v3` | [grapes_v2](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v2) |
| `sam3_grapes_v1.pt` | Meta's `sam3.pt` | 1 labelled clip (8 frames, 315 clusters), 20 epochs, 11 Nov 2026 | 43.6 → 62.2 on 5 val clips; 54.4 → 67.6 on the 12 val clips of `grapes_v2`; 42.6 → 59.2 on the 33 val clips of `grapes_v3` | [grapes_v1](https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/tag/grapes_v1) |

### Using a shared model

Download the parts into this folder, join them and check the result:

```bash
cd ~/Capstone-MSU_Fruit/sam3_pipeline/model
curl -L -O https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/download/grapes_v3/sam3_grapes_v3.pt.part-aa
curl -L -O https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/download/grapes_v3/sam3_grapes_v3.pt.part-ab
curl -L -O https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/download/grapes_v3/sam3_grapes_v3.pt.sha256
curl -L -O https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit/releases/download/grapes_v3/sam3_grapes_v3.json
cat sam3_grapes_v3.pt.part-* > sam3_grapes_v3.pt
sha256sum -c sam3_grapes_v3.pt.sha256
rm sam3_grapes_v3.pt.part-*
```

The check prints `sam3_grapes_v3.pt: OK`. `run.py` then uses this model, the newest `.pt` here. The models of the earlier rounds come down the same way, with `grapes_v2` or `grapes_v1` in place of `grapes_v3` in every line.
