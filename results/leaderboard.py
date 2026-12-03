"""Reading the leaderboard table: what each of its lines is.

make_figures.py and make_tables.py read the table through this file, so a model has the
same name, the same training round and the same place in every figure and table of
RESULTS.md.

A line's name says what the model is. These are the shapes the table uses
(../sam2_pipeline/README.md, step 4):

    <model> · … · zero-shot                           a model as it was released,
    <model> · … · pretrained                          or trained on public data
    <model> · … → fine-tuned on our clips (<run>)     trained on our clips
    <detector> → <model> …                            a detector, then a model
    <model> · … · box                                 a person marks each cluster
    <model> · … · click                               on the first frame

A training round is the run name given to hpcc/run_all.sh, such as grapes_v2. A detector
trained in that round is named after its model and the round, such as yolo26_grapes_v2.
The figures and the tables show the latest three rounds side by side; rounds are put in
the order of their names (grapes_v9 before grapes_v10).

A name of another shape is kept as it is and counts as a model that was not trained on
our clips. Both scripts print such names when they run.
"""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARROW = " → "
# How many training rounds the figures and the tables show side by side.
SHOWN = 3
# "fine-tuned on our clips (grapes_v2)", "fine-tuned (grapes_v2)" and "(grapes_v2,
# shipped)" all name the run grapes_v2.
TRAINED = re.compile(r"fine-tuned(?: on our clips)? \((\w+)(?:, [^)]*)?\)")
# The end of a name whose one model was trained on our clips.
ALONE = re.compile(ARROW + TRAINED.pattern + "$")
# The end of a name whose model was not trained on our clips.
RELEASED = re.compile(r" · (zero-shot|pretrained|trained on [^·→]+)$")
NUMBERS = {
    "F1": "F1",
    "precision": "precision",
    "recall": "recall",
    "J&F": "J&F",
    "J": "J",
    "F": "F",
    "truth": "objects / frame (truth)",
    "error": "count error / frame",
    "bias": "count bias / frame",
}


def number(text) -> float:
    """A cell of the table as a number, not-a-number when it is empty."""
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def natural(text: str) -> list:
    """A key that sorts grapes_v9 before grapes_v10."""
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def short(run: str | None) -> str:
    """grapes_v2 → v2."""
    return "" if run is None else run.removeprefix("grapes_")


def first(name: str) -> str:
    """The part of a name before its first " · "."""
    return name.split(" · ")[0].strip()


def yolo(name: str) -> tuple[str, str | None] | None:
    """One of the project's own detectors, from its name in the table: how the page
    names it and the run that trained it on our clips. yolo26 is trained on WGISD only,
    yolo26_<run> on WGISD and then on our clips, yolo_<run> on our clips alone.
    """
    name = name.strip()
    if name.lower().startswith("yoloe"):
        return "YOLOE text prompt", None
    if m := re.fullmatch(r"(yolo\d+)_(\w+)", name):
        return f"{m[1].upper()} (WGISD, then our clips)", m[2]
    if m := re.fullmatch(r"yolo_(\w+)", name):
        return "Our YOLO", m[1]
    if re.fullmatch(r"yolo\d+", name):
        return f"{name.upper()} (WGISD only)", None
    return None


def chain(name: str) -> bool:
    """A detector in front of a model: an arrow other than the one in front of
    "fine-tuned on our clips".
    """
    return ARROW in ALONE.sub("", name)


class Names:
    """What every name in one table says. It looks at all of them first, because two
    things about a name depend on the others: which round a run such as
    rtdetr_grapes_v3 belongs to, and whether a model is also the detector of a chain.
    """

    def __init__(self, names: list[tuple[str, str]]):
        automatic = [name for name, kind in names if kind != "prompted"]
        self.heads = {first(n.split(ARROW)[0]) for n in automatic if chain(n)}
        runs = {run for name, _ in names for run in TRAINED.findall(name)}
        # yolo26_grapes_v2 names its round by itself, also in a table where no other
        # model was trained in grapes_v2.
        ours = [found[1] for name in runs | self.heads if (found := yolo(name))]
        self.runs = runs | {run for run in ours if run}
        self.unknown: list[str] = []

    def round_of(self, run: str) -> tuple[str, str]:
        """A run name as (what is in front of the round, the round): grapes_v2 is a
        round by itself, and rtdetr_grapes_v2 is in it when the table has grapes_v2.
        """
        inside = [r for r in self.runs if r != run and run.endswith("_" + r)]
        if not inside:
            return "", run
        found = min(inside, key=len)
        return run[: -len(found) - 1], found

    def detector(self, name: str) -> tuple[str, str | None]:
        """A detector's name on the page and its round."""
        if found := yolo(name):
            return found
        front, found = self.round_of(name)
        return (front, found) if front else (name, None)

    def describe(self, name: str, kind: str) -> dict:
        """What one line is.

        what: "text" (a model asked by text), "chain" (a detector, then a model),
        "detector" (a detector alone), "model" (any other model alone) or "prompted" (a
        person's box or click). runs: the round each of its models was trained in, None
        for a model that was not trained on our clips. group: its name without the
        round, the same in every round.
        """
        if kind == "prompted":
            return self.prompted(name)
        if chain(name):
            return self.chained(name)
        tuned = TRAINED.search(name)
        if " · text " in name:
            model = first(name)
            if tuned:
                return dict(
                    what="text",
                    label=f"{model}, fine-tuned",
                    runs=(self.round_of(tuned[1])[1],),
                    group=f"{model}, text prompt",
                    model=model,
                )
            label = f"{model}, as released"
            return dict(what="text", label=label, runs=(None,), group="", model=model)
        identity = tuned[1] if tuned else first(name)
        if yolo(identity) or identity in self.heads:
            found = self.detector(identity)
            if not (yolo(identity) or found[1] or RELEASED.search(name)):
                self.unknown.append(name)
            label = f"{found[0]} alone"
            return dict(
                what="detector",
                label=label,
                runs=(found[1],),
                group=label,
                detector=found,
            )
        if tuned:
            model = first(name)
            return dict(
                what="model",
                label=f"{model}, fine-tuned",
                runs=(self.round_of(tuned[1])[1],),
                group=model,
                model=model,
            )
        if not RELEASED.search(name):
            self.unknown.append(name)
        return dict(what="model", label=name, runs=(None,), group="", model=name)

    def chained(self, name: str) -> dict:
        """A detector in front of a model."""
        head, tail = name.split(ARROW, 1)
        found = self.detector(first(head))
        if not (yolo(first(head)) or found[1] or RELEASED.search(head)):
            self.unknown.append(name)
        tuned = TRAINED.search(tail)
        model = re.sub(r"( ·)? (pretrained|zero-shot|fine-tuned.*)$", "", tail).strip()
        if tuned:
            state = "fine-tuned"
        else:
            state = "pretrained" if "pretrained" in tail else "as released"
        follower = (model, self.round_of(tuned[1])[1] if tuned else None)
        return dict(
            what="chain",
            label=f"{found[0]}{ARROW}{state} {model}",
            runs=(found[1], follower[1]),
            group=f"{found[0]}{ARROW}{model}",
            detector=found,
            follower=follower,
            state=state,
        )

    def prompted(self, name: str) -> dict:
        """A model that follows a person's box or click."""
        parts = name.split(" · ")
        if len(parts) < 3 or parts[-1] not in ("box", "click"):
            self.unknown.append(name)
            return dict(
                what="prompted",
                label=name,
                runs=(None,),
                group="",
                model=name,
                prompt="",
            )
        tuned = TRAINED.search(name)
        state = "fine-tuned on our clips" if tuned else " · ".join(parts[1:-1])
        return dict(
            what="prompted",
            label=f"{parts[0]}, {state}",
            runs=(self.round_of(tuned[1])[1] if tuned else None,),
            group=parts[0],
            model=parts[0],
            prompt=parts[-1],
        )


def read(path: Path) -> tuple[list[dict], list[str]]:
    """Every line of the table, and the names of another shape than the ones above."""
    with open(path, encoding="utf-8", newline="") as f:
        lines = [
            line for line in csv.DictReader(f) if (line.get("model") or "").strip()
        ]
    names = Names([(line["model"], line.get("kind") or "") for line in lines])
    rows = []
    for line in lines:
        row = names.describe(line["model"], line.get("kind") or "")
        row["name"] = line["model"]
        for key, column in NUMBERS.items():
            row[key] = number(line.get(column))
        tracks = (line.get("tracks found / true") or "/").split("/")
        row["tracks"], row["labelled"] = number(tracks[0]), number(tracks[-1])
        trained = {run for run in row["runs"] if run}
        # One round for the whole line, when its models agree on one.
        row["run"] = trained.pop() if len(trained) == 1 else None
        row["one_round"] = len(set(row["runs"])) == 1
        rows.append(row)
    return rows, list(dict.fromkeys(names.unknown))


class Rounds:
    """The training rounds of the table, and the ones the page shows: the latest three,
    or the ones named with --rounds.
    """

    def __init__(self, rows: list[dict], chosen: list[str] | None = None):
        found = {run for row in rows for run in row["runs"] if run}
        self.found = sorted(found, key=natural)
        if chosen:
            by_short = {short(run): run for run in self.found}
            chosen = [by_short.get(run, run) for run in chosen]
            twice = len(set(chosen)) < len(chosen)
            if len(chosen) > SHOWN or twice or set(chosen) - found:
                raise SystemExit(
                    f"--rounds takes one to {SHOWN} of the table's rounds, the "
                    "earliest first. The table has: "
                    f"{', '.join(self.found) or 'none'}"
                )
        self.shown = list(chosen) if chosen else self.found[-SHOWN:]

    @property
    def left_out(self) -> list[str]:
        """The table's rounds that are not shown."""
        return [run for run in self.found if run not in self.shown]

    def keep(self, rows: list[dict]) -> list[dict]:
        """The lines whose models are from the rounds shown or from no round."""
        shown = set(self.shown) | {None}
        return [row for row in rows if set(row["runs"]) <= shown]

    def order(self, run: str | None) -> int:
        """A model that was not trained on our clips first, then the rounds shown."""
        return 0 if run is None else 1 + self.shown.index(run)


def arguments(parser) -> None:
    """What both scripts take on the command line: the table and the rounds."""
    parser.add_argument(
        "table",
        type=Path,
        nargs="?",
        default=HERE / "leaderboard_val.csv",
        help="the leaderboard to read (default: leaderboard_val.csv in this folder)",
    )
    parser.add_argument(
        "--rounds",
        nargs="+",
        metavar="ROUND",
        help=f"the one to {SHOWN} training rounds to show, the earliest first, such "
        f"as grapes_v1 grapes_v3 (default: the latest {SHOWN} in the table)",
    )


def load(path: Path, chosen: list[str] | None = None) -> tuple[list[dict], Rounds]:
    """The lines to show and their rounds, with a word on what is left out."""
    rows, unknown = read(path)
    rounds = Rounds(rows, chosen)
    if rounds.shown:
        print("rounds shown:", ", ".join(rounds.shown))
    if rounds.left_out:
        print(
            f"rounds left out: {', '.join(rounds.left_out)} (--rounds names the ones "
            "to show)"
        )
    for name in unknown:
        print(f"a name of another shape, kept as it is and without a round: {name}")
    return rounds.keep(rows), rounds


def named(row: dict) -> str:
    """The line's name on the page, with its round."""
    return f"{row['label']} · {short(row['run'])}" if row["run"] else row["label"]


def ranked(rows: list[dict]) -> list[dict]:
    """The automatic models whose parts are from one round, best F1 first. A detector of
    one round in front of a model of another is left to the grid of detectors.
    """
    keep = [
        row
        for row in rows
        if row["what"] != "prompted" and row["one_round"] and not math.isnan(row["F1"])
    ]
    return sorted(keep, key=lambda row: -row["F1"])


def across_rounds(models: list[dict], rounds: Rounds) -> dict[str, list]:
    """The models trained in two or more of the rounds shown: name → its line in each
    round shown, the earliest round first, None for a round the model was not trained
    in. The model whose latest round is the best comes first.
    """
    groups: dict[str, dict[str, dict]] = {}
    for m in models:
        if m["run"] in rounds.shown and m["group"]:
            groups.setdefault(m["group"], {})[m["run"]] = m
    several = {
        name: [group.get(run) for run in rounds.shown]
        for name, group in groups.items()
        if len(group) > 1
    }
    return dict(sorted(several.items(), key=lambda item: -latest(item[1])["F1"]))


def latest(lines: list) -> dict:
    """A model's line in the latest round it has one for."""
    return [line for line in lines if line][-1]


OWN_PROMPT = "No detector"


def detector_grid(rows: list[dict]) -> tuple[list, list, dict]:
    """F1 of each detector alone and in front of each model.

    Returns the columns (None for the detector alone, then each model that follows a
    detector as (model, round, state)), the lines (each detector as (name, round), the
    best one first, then OWN_PROMPT for the models that find the clusters from their own
    text prompt) and the cells: (line, column) → F1. All three are empty when the table
    has no detector in front of a model.
    """
    scored = [r for r in rows if not math.isnan(r["F1"])]
    chains = [r for r in scored if r["what"] == "chain"]
    if not chains:
        return [], [], {}
    state = {r["follower"]: r["state"] for r in chains}
    followers = sorted(state, key=lambda f: (natural(f[0]), natural(f[1] or "")))
    columns = [None] + [(model, run, state[(model, run)]) for model, run in followers]
    of = dict(zip(followers, columns[1:]))
    cells: dict[tuple, float] = {}
    for r in scored:
        if r["what"] == "detector":
            cells.setdefault((r["detector"], None), r["F1"])
        elif r["what"] == "chain":
            cells.setdefault((r["detector"], of[r["follower"]]), r["F1"])
    best: dict[tuple, float] = {}
    for (line, _), score in cells.items():
        best[line] = max(best.get(line, score), score)
    lines = sorted(best, key=lambda line: -best[line])
    own = {
        (OWN_PROMPT, of[(r["model"], r["run"])]): r["F1"]
        for r in scored
        if r["what"] == "text" and (r["model"], r["run"]) in of
    }
    if own:
        lines.append(OWN_PROMPT)
        cells.update(own)
    return columns, lines, cells


def prompted_lines(rows: list[dict]) -> list[dict]:
    """The models that follow a person's box or click. A model scored twice keeps its
    later line.
    """
    latest = {}
    for r in rows:
        if r["what"] == "prompted" and r["prompt"] and not math.isnan(r["J&F"]):
            latest[(r["model"], r["prompt"], r["run"])] = r
    return list(latest.values())
