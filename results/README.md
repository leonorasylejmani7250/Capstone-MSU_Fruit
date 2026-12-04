# results — the latest training round, explained

[`RESULTS.md`](RESULTS.md) explains the leaderboard of the latest training round. `leaderboard_val.csv` is that round's table. `make_figures.py` draws the page's figures from it into `figures/`, `make_tables.py` writes the page's tables, and `publish.py` puts the page on GitHub. The text of the page is written by hand.

## After a new leaderboard

A round is written up and published on the HPCC, in the clone where its leaderboard was made. No file is carried to a second computer: the table, the figures, the commit, the push and the release all start in this folder.

The leaderboard is step 4 of [`../sam2_pipeline/README.md`](../sam2_pipeline/README.md#4-the-leaderboard). Then:

**1. Draw the figures and write the tables.**

```bash
cd ~/Capstone-MSU_Fruit/results
source hpcc/activate.sh
cp ../data/results/leaderboard_val.csv .
python make_figures.py
python make_tables.py
```

A few seconds. Each script prints the rounds it shows and what it has made.

**2. Rewrite the text.** Read the text of `RESULTS.md` against the new tables and figures, and rewrite what no longer holds. Its headings and sentences name the rounds and quote numbers. On the HPCC that is `nano RESULTS.md` in the terminal, or *Files* in OnDemand (<https://ondemand.hpcc.msu.edu>), which also shows the figures.

**3. Publish.**

```bash
cd ~/Capstone-MSU_Fruit/results
source hpcc/activate.sh
python publish.py
```

It prints every command it runs and ends with `Published.` and the addresses of the page and of the release. In this order it:

- stops when the page is not the table's: tables or figures that were not made again, or a text that never names the new round;
- commits what changed in this folder, and nothing else of the clone;
- takes in what the team pushed in the meantime, then pushes;
- puts `leaderboard_val.csv` on the round's GitHub release, which is named after the round, such as `grapes_v2`. A release that is not there yet is made on the commit just pushed. One that is there keeps its tag.

`python publish.py --check` says what it would do and changes nothing. Run again after a correction to the page, `publish.py` sends the correction and leaves the rest of what GitHub has as it is. It needs the GitHub login of [`../hpcc/README.md`](../hpcc/README.md#1-set-up-once-per-person), step 1, once per person.

The round's fine-tuned models go on the same release, each from its own folder: [SAM 2.1](../sam2_pipeline/model/README.md), [SAM 3](../sam3_pipeline/model/README.md), [SAM 3.1](../sam3_1_pipeline/model/README.md).

**Without the HPCC.** The table is in git, so any one computer can make the figures and the tables again from a clone: `python -m pip install -r requirements.txt` with Python 3.9 or newer, then the last two lines of the first block.

## What the page shows

- **The latest three training rounds side by side**, with the models that were not trained on our clips. A training round is a run name given to `hpcc/run_all.sh`, such as `grapes_v2`. Rounds are put in the order of their names, `grapes_v9` before `grapes_v10`. A round before those three stays in `leaderboard_val.csv` and is left out of the figures and the tables.
- **A round is shown with the lines the table has for it.** Every line of the table is scored on the same val clips. After val clips were added, the SAM 3 and SAM 3.1 models of the earlier rounds are scored again only once their masks cover the new clips ([`../hpcc/README.md`](../hpcc/README.md#4-fine-tune-every-model-and-score-them-all), step 4, "Rows the chain does not make"); until then those rounds lack these models.
- **Other rounds:** `python make_figures.py --rounds grapes_v1 grapes_v3`, one to three names with the earliest first, and the same for `make_tables.py`. One name shows that round alone.
- **Another table:** `python make_figures.py ../data/results/leaderboard_val.csv` reads it without copying it here, and the same for `make_tables.py`.
- **A new model** needs no change in this folder when its row is named like the others ([`../ADDING_A_MODEL.md`](../ADDING_A_MODEL.md#the-rows-name), "The row's name"). A row with a name of another shape is kept under that name, as a model that was not trained on our clips, and both scripts print it.

## The figures

| File | What it shows |
|---|---|
| `figures/f1.png` | F1 of every automatic model, best first |
| `figures/precision_recall.png` | Precision against recall, with an arrow from each round of a model to its next |
| `figures/marks_per_frame.png` | What each model marks in an average frame: clusters found, missed, and wrong marks |
| `figures/counting.png` | Count bias and count error per frame, and tracks over the clips |
| `figures/rounds.png` | F1, precision and recall of each model, round by round |
| `figures/detectors.png` | F1 of each detector alone and in front of each model that follows its boxes |
| `figures/prompted.png` | J&F, J and F of each model that follows a person's box or click |

The first four show the models whose parts come from one training round; a detector of one round in front of a model of another is in `detectors.png`. A figure the table has nothing for is not drawn: `rounds.png` needs models from two rounds. A model that lacks a number a figure needs is left out of that figure, and the script prints its name.

Every figure carries a note of the table and the rounds it was drawn from, inside the file. `publish.py` reads the note, so a figure of an earlier table is not published under a new one, whichever computer drew it. Drawn again from the same table, the figures come out as they are; with another version of matplotlib a figure can differ by a pixel in its text, and git then shows it as changed.

## The tables

| Table in `RESULTS.md` | What it shows | The same lines as |
|---|---|---|
| `automatic` | Every automatic model, best F1 first | `figures/f1.png` |
| `detectors` | F1 of each detector alone and in front of each model | `figures/detectors.png` |
| `prompted` | J&F, J and F with a person's box or click | `figures/prompted.png` |
| `rounds` | Each model round by round | `figures/rounds.png` |

`make_tables.py` writes each table between two lines of `RESULTS.md` that GitHub does not show, `<!-- table: automatic -->` and `<!-- end of table -->`. A table edited by hand is written over at the next run. Each number is rounded to one decimal from the full value in `leaderboard_val.csv`.

## Files

| File | What it is |
|---|---|
| `RESULTS.md` | The results page. |
| `leaderboard_val.csv` | The leaderboard of the latest training round, as `fruit.py evaluate` wrote it. |
| `make_figures.py` | Draws `figures/*.png`. |
| `make_tables.py` | Writes the tables of `RESULTS.md`. |
| `publish.py` | Commits this folder, pushes it and puts the table on the round's release. |
| `leaderboard.py` | How a line of the leaderboard is read: the model's name on the page, its training round, the rounds that are shown. The three scripts use it. |
| `requirements.txt` | The Python packages. |
| `hpcc/` | On the HPCC: `setup_env.sh` builds the environment `~/envs/fruit_results`, which also holds `gh`, GitHub's command line; `activate.sh` switches a terminal to it ([`../hpcc/README.md`](../hpcc/README.md#the-environments)). |
| `tests/` | Checks of the scripts and of this folder (next section). |

## Check

```bash
cd ~/Capstone-MSU_Fruit/results
source hpcc/activate.sh
python -m unittest discover -s tests
```

Under a minute, and it ends with `OK`. Two checks look at this folder as it is:

- `the page holds the tables of the leaderboard` fails when a table in `RESULTS.md` is not the one `leaderboard_val.csv` gives. Then: `python make_tables.py`.
- `figures holds the figures of the leaderboard` fails when `figures/` lacks a figure the table gives, has one it does not give, or holds one drawn from another table. Then: `python make_figures.py`.

The others read `tests/leaderboard_grapes_v2.csv`, the leaderboard of round `grapes_v2` kept as it was, so they do not change when a new round's table arrives:

- `test_results.py`: what each name says, which rounds are shown, and that every figure is drawn, also for a table with a later round and for one with models of other kinds.
- `test_publish.py` runs `publish.py` against stand-ins for GitHub and for `gh` in a temporary folder, so nothing leaves the computer: a round is committed, pushed and released once; a page that is not the table's is not published; a teammate's push is taken in first; a clone that lacks the login is told so.
