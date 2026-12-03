"""Write the tables of RESULTS.md from the leaderboard table.

    python make_tables.py
        reads leaderboard_val.csv in this folder
    python make_tables.py ../data/results/leaderboard_val.csv
        reads that table instead
    python make_tables.py --rounds grapes_v1 grapes_v3
        shows these training rounds, the earliest first
        → the four tables of RESULTS.md

RESULTS.md marks the place of each table with two lines:

    <!-- table: automatic -->
    <!-- end of table -->

The script writes the table between them and leaves the rest of the page as it is: the
text is written by hand. The four tables are automatic (every automatic model),
detectors (each detector alone and in front of each model), prompted (a person's box or
click) and rounds (each model from training round to training round). They show the
same lines as the figures of make_figures.py; leaderboard.py says how a line of the
table is read. A number is rounded to one decimal from the table's full value.
"""

from __future__ import annotations

import argparse
import math
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import leaderboard as lb
from leaderboard import Rounds, ranked, short

HERE = Path(__file__).resolve().parent
PAGE = HERE / "RESULTS.md"
START, END = "<!-- table: {} -->", "<!-- end of table -->"


def tenth(value: float) -> Decimal:
    """Rounded to one decimal from the table's full value."""
    return Decimal(value).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)


def one(value: float | Decimal, sign: bool = False) -> str:
    """A number with one decimal, an empty cell when the table has none. sign: a plus
    in front of a number above zero.
    """
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        value = tenth(value)
    if value == 0:
        return "0.0"
    return (f"{value:+}" if sign else f"{value}").replace("-", "−")


def whole(value: float) -> str:
    """A whole number, an empty cell when the table has none."""
    return "" if math.isnan(value) else f"{value:.0f}"


def of_round(run: str | None) -> str:
    """The round as the tables name it: v2, or a dash for no round."""
    return short(run) if run else "—"


def table(header: list[str], lines: list[list[str]]) -> list[str]:
    """A Markdown table, or nothing when it has no lines."""
    if not lines:
        return []
    rows = [header, ["---"] * len(header)] + lines
    return ["| " + " | ".join(row) + " |" for row in rows]


def automatic(rows: list[dict], rounds: Rounds) -> list[str]:
    """Every automatic model whose parts are from one round, best F1 first."""
    models = ranked(rows)
    labelled = {whole(m["labelled"]) for m in models} - {""}
    found = "Clusters found"
    if len(labelled) == 1:
        found += f" (of {labelled.pop()})"
    header = ["Model", "Round", "F1", "Precision %", "Recall %", found]
    header += ["Count error / frame", "Count bias / frame"]
    lines = [
        [
            m["label"],
            of_round(m["run"]),
            one(m["F1"]),
            one(m["precision"]),
            one(m["recall"]),
            whole(m["tracks"]),
            one(m["error"]),
            one(m["bias"], sign=True),
        ]
        for m in models
    ]
    return table(header, lines)


def detectors(rows: list[dict], rounds: Rounds) -> list[str]:
    """F1 of each detector alone and in front of each model, as in detectors.png."""
    columns, names, cells = lb.detector_grid(rows)
    header = ["Detector", "Round"]
    for column in columns:
        if column is None:
            header.append("Alone")
        else:
            model, run, state = column
            header.append(f"→ {model} `{short(run)}`" if run else f"→ {model}, {state}")
    lines = []
    for name in names:
        if name == lb.OWN_PROMPT:
            line = [f"{lb.OWN_PROMPT} (text prompt)", ""]
        else:
            line = [name[0], of_round(name[1])]
        scores = [cells.get((name, column), math.nan) for column in columns]
        lines.append(line + [one(score) for score in scores])
    return table(header, lines)


def prompted(rows: list[dict], rounds: Rounds) -> list[str]:
    """The models that follow a person's box or click, best J&F first."""
    models = sorted(lb.prompted_lines(rows), key=lambda m: -m["J&F"])
    header = ["Model", "Round", "Prompt", "J&F", "J", "F"]
    lines = [
        [
            m["label"],
            of_round(m["run"]),
            m["prompt"],
            one(m["J&F"]),
            one(m["J"]),
            one(m["F"]),
        ]
        for m in models
    ]
    return table(header, lines)


def between_rounds(rows: list[dict], rounds: Rounds) -> list[str]:
    """Each model trained in two or more of the rounds shown, round by round. A dash
    stands for a round the model was not trained in. With two rounds shown, Change is
    the difference of the two F1 numbers as the table shows them.
    """
    groups = lb.across_rounds(ranked(rows), rounds)
    if not groups:
        return []
    names = [f"`{short(run)}`" for run in rounds.shown]
    header = ["Model"] + [f"F1 {name}" for name in names]
    if len(names) == 2:
        header.append("Change")
    header += [
        f"{column} {' → '.join(names)}"
        for column in ("Precision %", "Recall %", "Count bias / frame")
    ]

    def cell(model: dict | None, key: str, sign: bool = False) -> str:
        return one(model[key], sign) if model else "—"

    lines = []
    for name, models in groups.items():
        line = [name] + [cell(m, "F1") for m in models]
        if len(names) == 2:
            before, after = models
            line.append(one(tenth(after["F1"]) - tenth(before["F1"]), sign=True))
        line += [
            " → ".join(cell(m, key, sign) for m in models)
            for key, sign in (("precision", False), ("recall", False), ("bias", True))
        ]
        lines.append(line)
    return table(header, lines)


TABLES = {
    "automatic": automatic,
    "detectors": detectors,
    "prompted": prompted,
    "rounds": between_rounds,
}


def fill(
    page: str, rows: list[dict], rounds: Rounds
) -> tuple[str, dict[str, int | None]]:
    """The page with its tables written again, and for each table the number of its
    lines: None when the page has no place for it.
    """
    lines: dict[str, int | None] = {}
    for name, write in TABLES.items():
        place = re.compile(
            re.escape(START.format(name)) + r"\n.*?" + re.escape(END), flags=re.DOTALL
        )
        if not place.search(page):
            lines[name] = None
            continue
        rows_of = write(rows, rounds)
        lines[name] = max(len(rows_of) - 2, 0)
        block = [START.format(name), ""] + (rows_of + [""] if rows_of else []) + [END]
        page = place.sub(lambda _: "\n".join(block), page, count=1)
    return page, lines


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    lb.arguments(p)
    args = p.parse_args()
    if not args.table.is_file():
        p.error(f"Missing {args.table}")
    rows, rounds = lb.load(args.table, args.rounds)
    before = PAGE.read_text(encoding="utf-8")
    after, lines = fill(before, rows, rounds)
    for name, count in lines.items():
        if count is None:
            print(
                f"{PAGE.name}: no place for the table '{name}'. It goes between the "
                f"lines {START.format(name)} and {END}"
            )
        else:
            print(f"{PAGE.name}: table '{name}', {count} lines")
    if after != before:
        PAGE.write_text(after, encoding="utf-8")
    print(f"{PAGE.name}: {'written' if after != before else 'already up to date'}")


if __name__ == "__main__":
    main()
