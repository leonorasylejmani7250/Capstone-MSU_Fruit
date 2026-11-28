# results — the latest training round, explained

[`RESULTS.md`](RESULTS.md) explains the leaderboard of the latest training round. `leaderboard_val.csv` is that round's table, and `make_figures.py` draws the page's figures from it into `figures/`.

## After a new leaderboard

The leaderboard is step 4 of [`../sam2_pipeline/README.md`](../sam2_pipeline/README.md#4-the-leaderboard). Then, on the HPCC:

```bash
cd ~/Capstone-MSU_Fruit/results
source ../sam2_pipeline/hpcc/activate.sh
cp ../data/results/leaderboard_val.csv .
python make_figures.py
```

A few seconds. It prints each figure it has drawn. Then update the tables and the text of `RESULTS.md` by hand, commit this folder, and attach `leaderboard_val.csv` to the round's GitHub release.

On another computer the last line is the same. It needs Python 3.9 or newer with `matplotlib`, which the SAM 2.1 and YOLO environments have.

## The figures

| File | What it shows |
|---|---|
| `figures/f1.png` | F1 of every automatic model, best first |
| `figures/precision_recall.png` | Precision against recall, with an arrow from each model's earlier round to its later one |
| `figures/marks_per_frame.png` | What each model marks in an average frame: clusters found, missed, and wrong marks |
| `figures/counting.png` | Count bias and count error per frame, and tracks over the clips |
| `figures/rounds.png` | F1, precision and recall of each model, round by round |
| `figures/detectors.png` | F1 of each detector alone and in front of each SAM model |
| `figures/prompted.png` | J&F, J and F of SAM 2.1 with a person's box or click |

The first four show the models whose parts come from one training round; a detector of one round in front of a SAM model of another is in `detectors.png`. A figure the table has nothing for is not drawn: `rounds.png` needs models from two rounds.

`python make_figures.py ../data/results/leaderboard_val.csv` draws another table without copying it here.
