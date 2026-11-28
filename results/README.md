# results — the latest training round, explained

[`RESULTS.md`](RESULTS.md) explains the leaderboard of the latest training round. `leaderboard_val.csv` is that round's table. `make_figures.py` draws the page's figures from it into `figures/`, and `make_tables.py` writes the page's tables. The text of the page is written by hand.

## After a new leaderboard

The leaderboard is step 4 of [`../sam2_pipeline/README.md`](../sam2_pipeline/README.md#4-the-leaderboard). Then, on the HPCC:

```bash
cd ~/Capstone-MSU_Fruit/results
source hpcc/activate.sh
cp ../data/results/leaderboard_val.csv .
python make_figures.py
python make_tables.py
```

A few seconds. Each script prints the rounds it shows and what it has made. Then:

1. Read the text of `RESULTS.md` against the new tables and figures, and rewrite what no longer holds. Its headings and sentences name the rounds and quote numbers.
2. Commit this folder.
3. Attach `leaderboard_val.csv` to the round's GitHub release.

On another computer: `python -m pip install -r requirements.txt` with Python 3.9 or newer, then the last two lines of the block.

## What the page shows

- **The latest training round next to the one before it**, with the models that were not trained on our clips. A training round is a run name given to `hpcc/run_all.sh`, such as `grapes_v2`. Rounds are put in the order of their names, `grapes_v9` before `grapes_v10`. An earlier round stays in `leaderboard_val.csv` and is left out of the figures and the tables.
- **Two other rounds:** `python make_figures.py --rounds grapes_v1 grapes_v3`, the earlier one first, and the same for `make_tables.py`. One name shows that round alone.
- **Another table:** `python make_figures.py ../data/results/leaderboard_val.csv` reads it without copying it here, and the same for `make_tables.py`.
- **A new model** needs no change in this folder when its row is named like the others ([`../hpcc/README.md`, "Adding a model"](../hpcc/README.md#adding-a-model)). A row with a name of another shape is kept under that name, as a model that was not trained on our clips, and both scripts print it.

## The figures

| File | What it shows |
|---|---|
| `figures/f1.png` | F1 of every automatic model, best first |
| `figures/precision_recall.png` | Precision against recall, with an arrow from each model's earlier round to its later one |
| `figures/marks_per_frame.png` | What each model marks in an average frame: clusters found, missed, and wrong marks |
| `figures/counting.png` | Count bias and count error per frame, and tracks over the clips |
| `figures/rounds.png` | F1, precision and recall of each model in the two rounds |
| `figures/detectors.png` | F1 of each detector alone and in front of each model that follows its boxes |
| `figures/prompted.png` | J&F, J and F of each model that follows a person's box or click |

The first four show the models whose parts come from one training round; a detector of one round in front of a model of another is in `detectors.png`. A figure the table has nothing for is not drawn: `rounds.png` needs models from two rounds. A model that lacks a number a figure needs is left out of that figure, and the script prints its name. Drawn again from the same table, the figures come out as they are; with another version of matplotlib a figure can differ by a pixel in its text, and git then shows it as changed.

## The tables

| Table in `RESULTS.md` | What it shows | The same lines as |
|---|---|---|
| `automatic` | Every automatic model, best F1 first | `figures/f1.png` |
| `detectors` | F1 of each detector alone and in front of each model | `figures/detectors.png` |
| `prompted` | J&F, J and F with a person's box or click | `figures/prompted.png` |
| `rounds` | Each model in the two rounds, with the change in F1 | `figures/rounds.png` |

`make_tables.py` writes each table between two lines of `RESULTS.md` that GitHub does not show, `<!-- table: automatic -->` and `<!-- end of table -->`. A table edited by hand is written over at the next run. Each number is rounded to one decimal from the full value in `leaderboard_val.csv`.

## Files

| File | What it is |
|---|---|
| `RESULTS.md` | The results page. |
| `leaderboard_val.csv` | The leaderboard of the latest training round, as `fruit.py evaluate` wrote it. |
| `make_figures.py` | Draws `figures/*.png`. |
| `make_tables.py` | Writes the tables of `RESULTS.md`. |
| `leaderboard.py` | How a line of the leaderboard is read: the model's name on the page, its training round, the rounds that are shown. Both scripts use it. |
| `requirements.txt` | The Python packages. |
| `hpcc/` | On the HPCC: `setup_env.sh` builds the environment `~/envs/fruit_results`, `activate.sh` switches a terminal to it ([`../hpcc/README.md`](../hpcc/README.md#the-environments)). |
| `tests/` | Checks of the scripts and of this folder (next section). |

## Check

```bash
cd ~/Capstone-MSU_Fruit/results
source hpcc/activate.sh
python -m unittest discover -s tests
```

About ten seconds, and it ends with `OK`. Two checks look at this folder as it is:

- `the page holds the tables of the leaderboard` fails when a table in `RESULTS.md` is not the one `leaderboard_val.csv` gives. Then: `python make_tables.py`.
- `figures holds the figures of the leaderboard` fails when `figures/` lacks a figure the table gives, or has one it does not give. Then: `python make_figures.py`.

The others read `tests/leaderboard_grapes_v2.csv`, the leaderboard of round `grapes_v2` kept as it was, so they do not change when a new round's table arrives: what each name says, which rounds are shown, and that every figure is drawn, also for a table with a later round and for one with models of other kinds.
