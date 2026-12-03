"""Checks of the scripts that make the figures and the tables of RESULTS.md.

Two of them look at this folder as it is: RESULTS.md must hold the tables that
leaderboard_val.csv gives, and figures/ the figures drawn from it. The others read
tests/leaderboard_grapes_v2.csv, the leaderboard of round grapes_v2 kept as it was, so
they do not change when a new round's table arrives: what a name says, which training
rounds are shown, and that every figure is drawn, also for a table with a later round
and for one with models the scripts have not seen.

Run from the results folder:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import importlib
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the results folder
sys.path.insert(0, str(HERE))
lb = importlib.import_module("leaderboard")
tables = importlib.import_module("make_tables")

# The latest round's table, and the table of round grapes_v2 kept as it was.
TABLE = HERE / "leaderboard_val.csv"
KEPT = HERE / "tests" / "leaderboard_grapes_v2.csv"
SAM3 = "SAM 3 · text 'grape cluster' → fine-tuned on our clips (grapes_v2)"


def later_round(lines: list[dict], name: str = "grapes_v10") -> list[dict]:
    """The table with every grapes_v2 line once more as a later round, three points
    up.
    """
    more = []
    for line in lines:
        if "grapes_v2" in line["model"]:
            new = dict(line, model=line["model"].replace("grapes_v2", name))
            for score in ("F1", "J&F", "J", "F"):
                if new[score]:
                    new[score] = str(min(float(new[score]) + 3, 99.0))
            more.append(new)
    return lines + more


def other_models(lines: list[dict]) -> list[dict]:
    """The table with a model, a detector and a prompted model of other families."""
    by_name = {line["model"]: line for line in lines}
    copies = {
        SAM3: "Mask2Former · COCO → fine-tuned on our clips (grapes_v2)",
        "SAM 3 · text 'grape cluster' · zero-shot": "Mask2Former · COCO · zero-shot",
        "yolo26 · WGISD → fine-tuned on our clips (yolo26_grapes_v2)": (
            "rtdetr-l · COCO → fine-tuned on our clips (rtdetr_grapes_v2)"
        ),
        "yolo26_grapes_v2 → SAM 3 · fine-tuned (grapes_v2)": (
            "rtdetr_grapes_v2 → Cutie · fine-tuned (grapes_v2)"
        ),
        "SAM 2.1 base_plus · pretrained · box": "SAM 2.1 large · pretrained · box",
        "YOLOE-26m 'grape cluster' · zero-shot": "a model named some other way",
    }
    return lines + [dict(by_name[old], model=new) for old, new in copies.items()]


class Names(unittest.TestCase):
    def check(self, cases: list[tuple]) -> list[str]:
        """Each case is a name, its kind, and what the scripts must read from it: what
        it is, its name on the page and its rounds. Returns the names of another shape.
        """
        reader = lb.Names([(name, kind) for name, kind, *_ in cases])
        for name, kind, *expected in cases:
            with self.subTest(name=name):
                row = reader.describe(name, kind)
                self.assertEqual([row["what"], row["label"], row["runs"]], expected)
        return reader.unknown

    def test_the_shapes_the_leaderboard_uses(self):
        v1, v2, auto = "grapes_v1", "grapes_v2", "automatic"
        ours = "fine-tuned on our clips"
        yolo26 = "YOLO26 (WGISD, then our clips)"
        sam2 = "SAM 2.1 base_plus"
        cases = [
            (SAM3, auto, "text", "SAM 3, fine-tuned", (v2,)),
            ("SAM 3.1 · text 'grape cluster' · zero-shot", auto)
            + ("text", "SAM 3.1, as released", (None,)),
            (f"yolo26 · WGISD → {ours} (yolo26_{v2})", auto)
            + ("detector", f"{yolo26} alone", (v2,)),
            (f"yolo26n-seg · pretrained → {ours} (yolo_{v1})", auto)
            + ("detector", "Our YOLO alone", (v1,)),
            ("yolo11 · trained on WGISD", auto)
            + ("detector", "YOLO11 (WGISD only) alone", (None,)),
            (f"yolo26_{v2} → SAM 3 · fine-tuned ({v1})", auto)
            + ("chain", f"{yolo26} → fine-tuned SAM 3", (v2, v1)),
            (f"yolo26 · trained on WGISD → {sam2} pretrained", auto)
            + ("chain", f"YOLO26 (WGISD only) → pretrained {sam2}", (None, None)),
            (f"{sam2} · {ours} ({v2}, shipped) · click", "prompted")
            + ("prompted", f"{sam2}, {ours}", (v2,)),
            (f"{sam2} · pretrained · box", "prompted")
            + ("prompted", f"{sam2}, pretrained", (None,)),
        ]
        self.assertEqual(self.check(cases), [])

    def test_models_of_other_families(self):
        v2, auto = "grapes_v2", "automatic"
        ours = "fine-tuned on our clips"
        cases = [
            (SAM3, auto, "text", "SAM 3, fine-tuned", (v2,)),
            (f"Mask2Former · COCO → {ours} ({v2})", auto)
            + ("model", "Mask2Former, fine-tuned", (v2,)),
            ("Mask2Former · COCO · zero-shot", auto)
            + ("model", "Mask2Former · COCO · zero-shot", (None,)),
            (f"rtdetr-l · COCO → {ours} (rtdetr_{v2})", auto)
            + ("detector", "rtdetr alone", (v2,)),
            (f"rtdetr_{v2} → Cutie · fine-tuned ({v2})", auto)
            + ("chain", "rtdetr → fine-tuned Cutie", (v2, v2)),
            ("a model named some other way", auto)
            + ("model", "a model named some other way", (None,)),
        ]
        self.assertEqual(self.check(cases), ["a model named some other way"])

    def test_the_kept_leaderboard_is_read_whole(self):
        rows, unknown = lb.read(KEPT)
        self.assertEqual(unknown, [])
        kinds = [r["what"] for r in rows]
        counts = {what: kinds.count(what) for what in sorted(set(kinds))}
        self.assertEqual(counts, {"chain": 20, "detector": 9, "prompted": 6, "text": 6})


class RoundsShown(unittest.TestCase):
    def rounds(self, runs: list[str], chosen=None):
        return lb.Rounds([dict(runs=(run,)) for run in runs], chosen)

    def test_the_latest_three_by_name(self):
        runs = ["grapes_v10", "grapes_v2", "grapes_v9", "grapes_v1"]
        rounds = self.rounds(runs)
        self.assertEqual(rounds.shown, ["grapes_v2", "grapes_v9", "grapes_v10"])
        self.assertEqual(rounds.left_out, ["grapes_v1"])
        self.assertEqual(self.rounds(runs[:2]).shown, ["grapes_v2", "grapes_v10"])

    def test_the_rounds_named_on_the_command_line(self):
        runs = ["grapes_v1", "grapes_v2", "grapes_v3", "grapes_v4"]
        self.assertEqual(
            self.rounds(runs, ["v1", "grapes_v3"]).shown, ["grapes_v1", "grapes_v3"]
        )
        self.assertEqual(
            self.rounds(runs, ["v1", "v2", "v4"]).shown,
            ["grapes_v1", "grapes_v2", "grapes_v4"],
        )
        with self.assertRaises(SystemExit):
            self.rounds(runs, ["grapes_v5"])
        with self.assertRaises(SystemExit):
            self.rounds(runs, ["v1", "v2", "v3", "v4"])
        with self.assertRaises(SystemExit):
            self.rounds(runs, ["v1", "v1"])

    def test_lines_of_other_rounds_are_left_out(self):
        rows, _ = lb.read(KEPT)
        rounds = lb.Rounds(rows, ["grapes_v2"])
        kept = {run for row in rounds.keep(rows) for run in row["runs"]}
        self.assertEqual(kept, {None, "grapes_v2"})


class Page(unittest.TestCase):
    def test_the_page_holds_the_tables_of_the_leaderboard(self):
        """If this fails: python make_tables.py, then read the text against them."""
        rows, _ = lb.read(TABLE)
        rounds = lb.Rounds(rows)
        page = tables.PAGE.read_text(encoding="utf-8")
        written, lines = tables.fill(page, rounds.keep(rows), rounds)
        self.assertNotIn(None, lines.values(), "a table has no place in the page")
        self.assertEqual(written, page)

    def rounds_table(self, lines: list[dict]) -> list[list[str]]:
        """The table of the rounds for these lines of a leaderboard, cell by cell."""
        with tempfile.TemporaryDirectory() as folder:
            table = Path(folder) / "table.csv"
            with open(table, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(lines[0]))
                writer.writeheader()
                writer.writerows(lines)
            rows, _ = lb.read(table)
        rounds = lb.Rounds(rows)
        written = tables.between_rounds(rounds.keep(rows), rounds)
        return [
            [cell.strip() for cell in line.strip("|").split("|")] for line in written
        ]

    def test_two_rounds_have_a_column_for_the_change(self):
        with open(KEPT, encoding="utf-8", newline="") as f:
            written = self.rounds_table(list(csv.DictReader(f)))
        self.assertEqual(written[0][:4], ["Model", "F1 `v1`", "F1 `v2`", "Change"])
        self.assertEqual(written[0][4], "Precision % `v1` → `v2`")
        sam3 = next(line for line in written if line[0] == "SAM 3, text prompt")
        self.assertEqual(sam3[1:5], ["67.6", "69.6", "+2.0", "74.2 → 85.3"])

    def test_three_rounds_stand_side_by_side(self):
        with open(KEPT, encoding="utf-8", newline="") as f:
            lines = later_round(list(csv.DictReader(f)))
        # SAM 3.1 has no line in the first round here
        gone = "SAM 3.1 · text 'grape cluster' → fine-tuned on our clips (grapes_v1)"
        written = self.rounds_table([line for line in lines if line["model"] != gone])
        self.assertEqual(
            written[0][:5],
            [
                "Model",
                "F1 `v1`",
                "F1 `v2`",
                "F1 `v10`",
                "Precision % `v1` → `v2` → `v10`",
            ],
        )
        by_name = {line[0]: line for line in written}
        self.assertEqual(
            by_name["SAM 3, text prompt"][1:5],
            ["67.6", "69.6", "72.6", "74.2 → 85.3 → 85.3"],
        )
        self.assertEqual(
            by_name["SAM 3.1, text prompt"][1:5],
            ["—", "65.1", "68.1", "— → 84.0 → 84.0"],
        )
        # the model whose latest round is the best comes first
        self.assertEqual(written[2][0], "SAM 3, text prompt")

    def test_numbers_are_rounded_from_the_full_value(self):
        self.assertEqual(tables.one(66.2501), "66.3")
        self.assertEqual(tables.one(72.7499), "72.7")
        self.assertEqual(tables.one(6.25), "6.3")
        self.assertEqual(tables.one(-8.94, sign=True), "−8.9")
        self.assertEqual(tables.one(5.3, sign=True), "+5.3")
        self.assertEqual(tables.one(-0.04, sign=True), "0.0")
        self.assertEqual(tables.one(float("nan")), "")


class Figures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.figures = importlib.import_module("make_figures")
        except ImportError as missing:
            raise unittest.SkipTest(f"needs matplotlib: {missing}") from missing
        with open(KEPT, encoding="utf-8", newline="") as f:
            cls.lines = list(csv.DictReader(f))

    def draw(self, lines: list[dict]):
        """Draw a table's figures into a folder of their own."""
        with tempfile.TemporaryDirectory() as folder:
            table = Path(folder) / "table.csv"
            with open(table, "w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(self.lines[0]))
                writer.writeheader()
                writer.writerows(lines)
            rows, unknown = lb.read(table)
            rounds = lb.Rounds(rows)
            made = self.figures.draw(
                rounds.keep(rows), rounds, Path(folder) / "figures"
            )
            sizes = [f.stat().st_size for f in (Path(folder) / "figures").glob("*.png")]
        return made, rounds, lb.ranked(rounds.keep(rows)), unknown, sizes

    def test_figures_holds_the_figures_of_the_leaderboard(self):
        """If this fails: python make_figures.py."""
        rows, _ = lb.read(TABLE)
        rounds = lb.Rounds(rows)
        with tempfile.TemporaryDirectory() as folder:
            made = self.figures.draw(rounds.keep(rows), rounds, Path(folder))
        drawn = {name for name, there in made.items() if there}
        pictures = {f.name for f in (HERE / "figures").glob("*.png")}
        self.assertEqual(pictures, drawn)
        note = self.figures.drawn_from(TABLE, rounds)
        for name in sorted(pictures):
            with self.subTest(figure=name):
                self.assertEqual(self.figures.note_in(HERE / "figures" / name), note)

    def test_every_figure_is_drawn(self):
        made, rounds, ranked, unknown, sizes = self.draw(self.lines)
        self.assertEqual(set(made), set(self.figures.FIGURES))
        self.assertTrue(all(made.values()), made)
        self.assertTrue(all(size > 10_000 for size in sizes), sizes)
        self.assertEqual(len(ranked), 23)

    def test_a_third_round_is_drawn_beside_the_two(self):
        made, rounds, ranked, unknown, _ = self.draw(later_round(self.lines))
        self.assertTrue(all(made.values()), made)
        self.assertEqual(rounds.shown, ["grapes_v1", "grapes_v2", "grapes_v10"])
        self.assertEqual(len(ranked), 31)
        blues = [self.figures.blue(rounds, run) for run in [None, *rounds.shown]]
        self.assertEqual(len(set(blues)), 4)

    def test_a_fourth_round_takes_the_place_of_the_earliest(self):
        lines = later_round(later_round(self.lines), "grapes_v11")
        made, rounds, ranked, unknown, _ = self.draw(lines)
        self.assertTrue(all(made.values()), made)
        self.assertEqual(rounds.shown, ["grapes_v2", "grapes_v10", "grapes_v11"])
        self.assertEqual(
            {r["run"] for r in ranked}, {None, "grapes_v2", "grapes_v10", "grapes_v11"}
        )
        self.assertEqual(len(ranked), 31)

    def test_one_round_alone(self):
        lines = [line for line in self.lines if "grapes_v1" not in line["model"]]
        made, rounds, ranked, unknown, _ = self.draw(lines)
        self.assertEqual(rounds.shown, ["grapes_v2"])
        self.assertFalse(made["rounds.png"])
        self.assertTrue(
            all(there for name, there in made.items() if name != "rounds.png")
        )

    def test_models_the_scripts_have_not_seen(self):
        made, rounds, ranked, unknown, _ = self.draw(other_models(self.lines))
        self.assertTrue(all(made.values()), made)
        self.assertEqual(unknown, ["a model named some other way"])
        labels = {lb.named(r) for r in ranked}
        for label in (
            "Mask2Former, fine-tuned · v2",
            "rtdetr alone · v2",
            "rtdetr → fine-tuned Cutie · v2",
            "a model named some other way",
        ):
            self.assertIn(label, labels)

    def test_a_table_without_lines(self):
        made, rounds, ranked, unknown, sizes = self.draw([])
        self.assertFalse(any(made.values()), made)
        self.assertEqual(sizes, [])


if __name__ == "__main__":
    unittest.main()
