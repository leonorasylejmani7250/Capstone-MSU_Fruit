"""Draw the figures of RESULTS.md from the leaderboard table.

    python make_figures.py
        reads leaderboard_val.csv in this folder
    python make_figures.py ../data/results/leaderboard_val.csv
        reads that table instead
        → figures/*.png in this folder

The table is the one `python fruit.py evaluate` writes (../sam2_pipeline). Needs
matplotlib and nothing else.

Blue means the same thing in every figure that colours models by training round: the
palest blue is a model that was never trained on our clips, and the later the round,
the darker the blue.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image

plt.switch_backend("Agg")  # files only, no window

HERE = Path(__file__).resolve().parent

INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, PALE_BLUE, ORANGE, RED = "#257de0", "#cce3fd", "#f47230", "#ec4647"
# Not trained on our clips, then the training rounds from the oldest to the newest.
NO_ROUND, FIRST, MIDDLE, LAST = "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"
# One blue from light to dark, for a score from 0 to 100.
HEAT = LinearSegmentedColormap.from_list(
    "blues",
    ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"],
)
LINE = 0.30  # inches for one model, in the figures with a model on each line
DPI = 160
TIP = dict(textcoords="offset points", va="center", fontsize=8.5)  # a number by a mark

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
    }
)


# ---------------------------------------------------------------- reading the table


def number(text) -> float:
    try:
        return float(text)
    except (TypeError, ValueError):
        return math.nan


def short(run: str | None) -> str:
    """grapes_v2 → v2."""
    return "" if run is None else run.removeprefix("grapes_")


def detector(name: str) -> tuple[str, str | None]:
    """A detector's name on the page and the round it was trained in, from its name in
    the table: yolo26 is trained on WGISD only, yolo26_<run> on WGISD and then on our
    clips, yolo_<run> on our clips alone.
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
    return name, None


def describe(name: str, kind: str) -> dict:
    """What a line of the table is, from its name.

    what: "text" (SAM 3 or SAM 3.1 asked by text), "chain" (a detector, then a SAM
    model), "detector" (a detector alone) or "prompted" (SAM 2.1 with a person's box or
    click). runs: the round each of its models was trained in, None for a model that
    was not trained on our clips. group: its name without the round.
    """
    if kind == "prompted":
        m = re.fullmatch(r"(SAM \S+) \S+ · (.+) · (box|click)", name)
        if not m:
            return dict(what="prompted", label=name, runs=(None,), prompt="", group="")
        run = re.search(r"\((\w+)\)", m[2])
        label = f"{m[1]}, {'fine-tuned' if run else 'pretrained'}"
        runs = (run[1] if run else None,)
        return dict(what="prompted", label=label, runs=runs, prompt=m[3], group="")
    tuned = re.fullmatch(r"(.*) → fine-tuned on our clips \((\w+)\)", name)
    if " · text " in name:
        sam = name.split(" · ")[0]
        if tuned:
            label, group = f"{sam}, fine-tuned", f"{sam}, text prompt"
            return dict(what="text", label=label, runs=(tuned[2],), group=group)
        return dict(what="text", label=f"{sam}, as released", runs=(None,), group="")
    if " → SAM " in name:
        left, right = name.split(" → SAM ", 1)
        found = detector(left.split(" · ")[0])
        m = re.fullmatch(r"(\S+).*?(pretrained|fine-tuned \((\w+)\))", right)
        follower = (f"SAM {m[1]}", m[3]) if m else (f"SAM {right}", None)
        state = "fine-tuned" if follower[1] else "pretrained"
        return dict(
            what="chain",
            label=f"{found[0]} → {state} {follower[0]}",
            runs=(found[1], follower[1]),
            detector=found,
            follower=follower,
            group=f"{found[0]} → {follower[0]}",
        )
    found = detector(tuned[2] if tuned else name.split(" · ")[0])
    label = f"{found[0]} alone"
    return dict(
        what="detector", label=label, runs=(found[1],), detector=found, group=label
    )


def read(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8", newline="") as f:
        for line in csv.DictReader(f):
            row = describe(line["model"], line["kind"])
            row["kind"] = line["kind"]
            for key in ("F1", "precision", "recall", "J&F", "J", "F"):
                row[key] = number(line.get(key))
            row["truth"] = number(line.get("objects / frame (truth)"))
            row["error"] = number(line.get("count error / frame"))
            row["bias"] = number(line.get("count bias / frame"))
            tracks = (line.get("tracks found / true") or "/").split("/")
            row["tracks"], row["labelled"] = number(tracks[0]), number(tracks[-1])
            trained = {run for run in row["runs"] if run}
            # One round for the whole line, when its models agree on one.
            row["run"] = trained.pop() if len(trained) == 1 else None
            row["one_round"] = len(set(row["runs"])) == 1
            rows.append(row)
    return rows


def natural(text: str) -> list:
    return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text)]


def dot(marker: str, colour: str, label: str) -> Line2D:
    """A marker for a legend."""
    look = dict(linestyle="", markersize=8, markeredgecolor=SURFACE)
    return Line2D([], [], marker=marker, color=colour, label=label, **look)


class Rounds:
    """The training rounds in the table, oldest first, and the blue of each."""

    def __init__(self, rows: list[dict]):
        runs = {run for row in rows for run in row["runs"] if run}
        self.runs = sorted(runs, key=natural)

    def colour(self, run: str | None) -> str:
        if run is None:
            return NO_ROUND
        newer = len(self.runs) - 1 - self.runs.index(run)
        if newer == 0:
            return LAST
        # Two rounds take the first and the last blue; past three rounds, the oldest
        # ones share the first.
        return MIDDLE if newer == 1 and len(self.runs) > 2 else FIRST

    def key(self, marker: str | None = None, untrained: bool = True) -> list:
        """The legend of the rounds, as squares or as markers."""
        names = [(None, "not trained on our clips")] if untrained else []
        names += [(run, f"round {short(run)}") for run in self.runs]
        if marker is None:
            return [Patch(color=self.colour(run), label=label) for run, label in names]
        return [dot(marker, self.colour(run), label) for run, label in names]


def named(row: dict) -> str:
    """The line's name on the page, with its round."""
    return f"{row['label']} · {short(row['run'])}" if row["run"] else row["label"]


def ranked(rows: list[dict]) -> list[dict]:
    """The automatic models whose parts are from one round, best F1 first. A detector of
    one round in front of a SAM model of another is left to the figure of detectors.
    """
    keep = [
        row
        for row in rows
        if row["kind"] == "automatic" and row["one_round"] and not math.isnan(row["F1"])
    ]
    return sorted(keep, key=lambda row: -row["F1"])


def across_rounds(models: list[dict], rounds: Rounds) -> dict[str, list[dict]]:
    """The models trained in more than one round: name → its lines, oldest first."""
    groups: dict[str, list[dict]] = {}
    for m in models:
        if m["run"] and m["group"]:
            groups.setdefault(m["group"], []).append(m)
    return {
        name: sorted(group, key=lambda m: rounds.runs.index(m["run"]))
        for name, group in groups.items()
        if len({m["run"] for m in group}) > 1
    }


# ------------------------------------------------------------------- drawing helpers


def figure(lines: int, panels: int = 1, width: float = 10.0):
    """A figure with one model on each line and a band on top for the heading."""
    height = 1.0 + LINE * lines + 0.75
    size = (width, height)
    fig, axes = plt.subplots(
        1, panels, figsize=size, sharey=True, squeeze=False, layout="constrained"
    )
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 1.0 / height), w_pad=0.12)
    return fig, list(axes[0])


def heading(fig, title: str, subtitle: str, *legends: list) -> None:
    """The title, a line under it, and a line for each legend."""
    height = fig.get_figheight()
    bold = dict(fontsize=13, fontweight="bold", va="center")
    fig.text(0.012, 1 - 0.26 / height, title, **bold)
    fig.text(0.012, 1 - 0.53 / height, subtitle, color=MUTED, va="center")
    for line, handles in enumerate(legends):
        legend = fig.legend(
            handles=handles,
            loc="center left",
            bbox_to_anchor=(0.004, 1 - (0.82 + 0.26 * line) / height),
            ncols=len(handles),
            handlelength=1.1,
            handletextpad=0.5,
            columnspacing=1.6,
        )
        fig.add_artist(legend)


def lines_axis(ax, labels: list[str], limits: tuple, title: str = "") -> None:
    """One model on each line, the first on top, and a light grid for the values."""
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlim(*limits)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=9.5, color=MUTED)


def value(ax, x: float, y: float, text: str, left: bool = False) -> None:
    """A number at the end of a bar, on the surface colour so a line behind it does
    not cross it.
    """
    ax.annotate(
        text.replace("-", "−"),
        (x, y),
        xytext=(-4 if left else 4, 0),
        ha="right" if left else "left",
        bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1),
        **TIP,
    )


def bars(ax, values: list[float], colours, fmt: str = "{:.1f}") -> None:
    """A thin bar for each line, with its number at the end."""
    for y, v in enumerate(values):
        if not math.isnan(v):
            colour = colours[y] if isinstance(colours, list) else colours
            ax.barh(y, v, height=0.5, color=colour)
            value(ax, v, y, fmt.format(v), left=v < 0)


def save(fig, path: Path) -> None:
    """Write the figure as a PNG with 256 colours: half the size, the same look."""
    drawn = io.BytesIO()
    fig.savefig(drawn, dpi=DPI)
    Image.open(drawn).convert("RGB").quantize(256).save(path, optimize=True)
    plt.close(fig)


# --------------------------------------------------------------------------- figures


def f1(rows: list[dict], rounds: Rounds):
    """Every automatic model by F1."""
    models = ranked(rows)
    if not models:
        return None
    fig, (ax,) = figure(len(models))
    lines_axis(ax, [named(m) for m in models], (0, 100))
    bars(ax, [m["F1"] for m in models], [rounds.colour(m["run"]) for m in models])
    ax.set_xlabel("F1 (0 to 100, higher is better)")
    heading(
        fig,
        "How well each model finds the clusters by itself",
        "F1 balances two things: finding the labelled clusters, marking nothing else.",
        rounds.key(),
    )
    return fig


SHAPES = {
    "text": ("o", "SAM 3 or SAM 3.1, asked by text"),
    "chain": ("s", "a YOLO in front of a SAM model"),
    "detector": ("^", "a YOLO alone"),
}


def precision_recall(rows: list[dict], rounds: Rounds):
    """Precision against recall, with the lines of equal F1."""
    models = [m for m in ranked(rows) if not math.isnan(m["precision"])]
    if not models:
        return None
    height = 8.2
    fig, ax = plt.subplots(figsize=(8.2, height), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0, 1, 1 - 1.3 / height))
    ax.set(xlim=(0, 100), ylim=(0, 100), aspect="equal")
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.spines["bottom"].set_visible(True)
    ax.tick_params(colors=MUTED)
    ax.set_xlabel("Recall: the share of the labelled clusters that the model finds (%)")
    ax.set_ylabel(
        "Precision: the share of the model's marks\nthat are labelled clusters (%)"
    )
    for score in (20, 40, 60, 80):
        recall = np.linspace(score / 2 + 0.5, 100, 200)
        precision = score * recall / (2 * recall - score)
        inside = precision <= 100
        ax.plot(recall[inside], precision[inside], color=AXIS, linewidth=0.8)
        end = (100, score * 100 / (200 - score))
        ax.annotate(f"F1 {score}", end, xytext=(-3, 3), ha="right", color=MUTED, **TIP)
    arrow = dict(arrowstyle="-|>", color=MUTED, linewidth=0.9, shrinkA=6, shrinkB=6)
    for group in across_rounds(models, rounds).values():
        for before, after in zip(group, group[1:]):
            tail = (before["recall"], before["precision"])
            ax.annotate(
                "",
                xy=(after["recall"], after["precision"]),
                xytext=tail,
                arrowprops=arrow,
            )
    for m in models:
        ax.scatter(
            m["recall"],
            m["precision"],
            s=80,
            marker=SHAPES[m["what"]][0],
            color=rounds.colour(m["run"]),
            edgecolors=SURFACE,
            linewidths=1.5,
            zorder=3,
            clip_on=False,
        )
    best = models[0]
    spot = (best["recall"], best["precision"])
    ax.annotate(named(best), spot, xytext=(8, 6), ha="left", **TIP)
    used = {m["what"] for m in models}
    shapes = [
        dot(mark, MUTED, text) for kind, (mark, text) in SHAPES.items() if kind in used
    ]
    heading(
        fig,
        "The two ways to be wrong: marking too much, finding too little",
        "Up is fewer wrong marks, right is fewer missed clusters. An arrow goes from a"
        " model's earlier round to its later one.",
        shapes,
        rounds.key("o"),
    )
    return fig


def marks(rows: list[dict], rounds: Rounds):
    """What each model marks in an average frame: found, missed and wrong.

    The table's precision and recall are taken over all frames together, so with the
    labelled clusters per frame (truth) and the count bias they give the three numbers:
    found = recall × truth, marked = truth + bias, wrong = marked - found.
    """
    models = [m for m in ranked(rows) if not math.isnan(m["bias"] + m["recall"])]
    if not models:
        return None
    for m in models:
        m["found"] = m["recall"] / 100 * m["truth"]
        m["wrong"] = max(m["truth"] + m["bias"] - m["found"], 0.0)
        marked = m["found"] + m["wrong"]
        if marked and abs(100 * m["found"] / marked - m["precision"]) > 0.05:
            print("marks_per_frame.png: precision does not follow from recall and bias")
            return None
    truth = models[0]["truth"]
    most = max(m["wrong"] for m in models) * 1.18 + 1
    fig, (ax,) = figure(len(models))
    lines_axis(ax, [named(m) for m in models], (-most, truth * 1.02))
    gap = dict(height=0.5, edgecolor=SURFACE, linewidth=1.2)
    for y, m in enumerate(models):
        ax.barh(y, truth - m["found"], left=m["found"], color=PALE_BLUE, **gap)
        ax.barh(y, m["found"], color=BLUE, **gap)
        ax.barh(y, -m["wrong"], color=ORANGE, **gap)
        ax.annotate(
            f"{m['wrong']:.1f}", (-m["wrong"], y), xytext=(-4, 0), ha="right", **TIP
        )
        ax.annotate(
            f"{m['found']:.1f}", (m["found"], y), xytext=(4, 0), ha="left", **TIP
        )
    ax.axvline(0, color=AXIS, linewidth=0.8)
    ax.spines["left"].set_visible(False)
    step = 10 if most > 12 else 5
    ticks = list(range(-step * int(most / step), int(truth), step))
    ax.set_xticks(ticks + [truth], [f"{abs(t)}" for t in ticks] + [f"{truth:.1f}"])
    ax.set_xlabel("Clusters per frame")
    heading(
        fig,
        "What each model marks in an average frame",
        f"To the right, the {truth:.1f} labelled clusters of a frame. To the left, the"
        " marks that match none of them.",
        [
            Patch(color=BLUE, label="found: marks on a labelled cluster"),
            Patch(color=PALE_BLUE, label="missed: labelled clusters with no mark"),
            Patch(color=ORANGE, label="wrong: marks on no labelled cluster"),
        ],
    )
    return fig


def counting(rows: list[dict], rounds: Rounds):
    """The counts: per frame with its sign, per frame without it, and over the clips."""
    models = [m for m in ranked(rows) if not math.isnan(m["bias"])]
    if not models:
        return None
    fig, (a, b, c) = figure(len(models), panels=3, width=12.5)
    labels = [named(m) for m in models]
    bias = [m["bias"] for m in models]
    limits = (min(bias + [0]) * 1.3 - 2, max(bias + [0]) * 1.3 + 3)
    lines_axis(a, labels, limits, "Count bias per frame")
    bars(a, bias, [BLUE if v < 0 else RED for v in bias], "{:+.1f}")
    a.axvline(0, color=AXIS, linewidth=0.8)
    a.spines["left"].set_visible(False)
    a.set_xlabel("the model's count\nminus the labelled count")
    error = [m["error"] for m in models]
    lines_axis(b, labels, (0, max(error) * 1.2), "Count error per frame")
    bars(b, error, BLUE)
    b.set_xlabel("the average gap\nto the labelled count")
    tracks = [m["tracks"] for m in models]
    labelled = models[0]["labelled"]
    lines_axis(c, labels, (0, max(tracks + [labelled]) * 1.16), "Tracks over the clips")
    c.axvline(labelled, color=INK, linewidth=1)
    bars(c, tracks, BLUE, "{:.0f}")
    c.set_xlabel(
        f"tracks the model made\n(the line: the {labelled:.0f} labelled clusters)"
    )
    heading(
        fig,
        "How far off the counts are",
        "Bias keeps the direction, so too many in one frame cancels too few in another."
        " Error does not.",
        [
            Patch(color=BLUE, label="counts too few"),
            Patch(color=RED, label="counts too many"),
        ],
    )
    return fig


def between_rounds(rows: list[dict], rounds: Rounds):
    """Each model that was trained in more than one round, round by round."""
    groups = across_rounds(ranked(rows), rounds)
    if not groups:
        return None
    names = sorted(groups, key=lambda name: -groups[name][-1]["F1"])
    fig, axes = figure(len(names), panels=3, width=12.5)
    titles = {"F1": "F1", "precision": "Precision %", "recall": "Recall %"}
    ring = dict(s=80, edgecolors=SURFACE, linewidths=1.5, zorder=3)
    for ax, (key, title) in zip(axes, titles.items()):
        lines_axis(ax, names, (0, 100), title)
        for y, name in enumerate(names):
            scores = [m[key] for m in groups[name]]
            colours = [rounds.colour(m["run"]) for m in groups[name]]
            ax.plot(scores, [y] * len(scores), color=AXIS, linewidth=2)
            ax.scatter(scores, [y] * len(scores), c=colours, **ring)
            last = scores[-1]
            if last >= max(scores):  # the number goes where no marker is
                side = dict(xytext=(8, 0), ha="left")
            elif last <= min(scores):
                side = dict(xytext=(-8, 0), ha="right")
            else:
                side = dict(xytext=(0, 8), ha="center", va="bottom")
            ax.annotate(f"{last:.1f}", (last, y), **{**TIP, **side})
    heading(
        fig,
        "What each training round changed",
        "The same models, trained again on more labelled clips. The number is the"
        " latest round's.",
        rounds.key("o", untrained=False),
    )
    return fig


def detectors(rows: list[dict], rounds: Rounds):
    """F1 of each detector alone and in front of each SAM model."""
    chains = [r for r in rows if r["what"] == "chain" and not math.isnan(r["F1"])]
    if not chains:
        return None

    def column(follower: tuple) -> str:
        sam, run = follower
        return f"→ {sam}\n{'round ' + short(run) if run else 'pretrained'}"

    def line(found: tuple) -> str:
        label, run = found
        return f"{label} · {short(run)}" if run else label

    followers = {r["follower"] for r in chains}
    in_order = sorted(followers, key=lambda f: (f[0], natural(f[1] or "")))
    columns = ["alone"] + [column(f) for f in in_order]
    cells: dict[str, dict[str, float]] = {}
    for r in rows:
        if r["what"] in ("detector", "chain") and not math.isnan(r["F1"]):
            where = "alone" if r["what"] == "detector" else column(r["follower"])
            cells.setdefault(line(r["detector"]), {}).setdefault(where, r["F1"])
    names = sorted(cells, key=lambda name: -max(cells[name].values()))
    own = "No detector: the SAM model's own text prompt"
    for r in rows:
        sam = (r["label"].split(",")[0], r["run"])
        if r["what"] == "text" and sam in followers:
            cells.setdefault(own, {})[column(sam)] = r["F1"]
    if own in cells:
        names.append(own)
    grid = np.array([[cells[n].get(c, math.nan) for c in columns] for n in names])
    height = 0.75 + 0.42 * len(names) + 0.9
    fig, ax = plt.subplots(figsize=(10.0, height), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.01, 1, 0.99 - 0.75 / height))
    shown = np.ma.masked_invalid(grid)
    image = ax.imshow(shown, cmap=HEAT, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(columns)), columns)
    ax.set_yticks(range(len(names)), names)
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", colors=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(names)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    for (y, x), score in np.ndenumerate(grid):
        if not math.isnan(score):
            ink = SURFACE if score > 55 else INK
            ax.text(x, y, f"{score:.1f}", ha="center", va="center", color=ink)
    scale = fig.colorbar(image, ax=ax, fraction=0.03, pad=0.02)
    scale.outline.set_visible(False)
    scale.set_label("F1")
    heading(
        fig,
        "Each detector alone, and in front of each SAM model",
        "F1. A detector finds the clusters; the SAM model outlines them and follows"
        " them through the clip.",
    )
    return fig


def prompted(rows: list[dict], rounds: Rounds):
    """SAM 2.1 following the clusters a person marked."""
    latest = {}
    for r in rows:  # a model scored twice keeps its later line
        if r["what"] == "prompted" and r["prompt"] and not math.isnan(r["J&F"]):
            latest[(r["prompt"], r["run"])] = r
    if not latest:
        return None
    order = [None] + rounds.runs
    models = sorted(latest.values(), key=lambda r: (r["prompt"], order.index(r["run"])))
    prompts = {"box": "a box", "click": "one click"}
    labels = [f"{prompts[m['prompt']]} · {named(m).split(', ')[1]}" for m in models]
    colours = [rounds.colour(m["run"]) for m in models]
    titles = {
        "J&F": "J&F: the average of the two",
        "J": "J: overlap with the labelled mask",
        "F": "F: how closely the outline follows",
    }
    fig, axes = figure(len(models), panels=3, width=12.5)
    for ax, (key, title) in zip(axes, titles.items()):
        lines_axis(ax, labels, (0, 100), title)
        bars(ax, [m[key] for m in models], colours)
    heading(
        fig,
        "SAM 2.1 following the clusters a person marked on the first frame",
        "0 to 100, higher is better. A different scale from F1: not to be compared with"
        " the other figures.",
        rounds.key(),
    )
    return fig


FIGURES = {
    "f1.png": f1,
    "precision_recall.png": precision_recall,
    "marks_per_frame.png": marks,
    "counting.png": counting,
    "rounds.png": between_rounds,
    "detectors.png": detectors,
    "prompted.png": prompted,
}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "table",
        type=Path,
        nargs="?",
        default=HERE / "leaderboard_val.csv",
        help="the leaderboard to draw (default: leaderboard_val.csv in this folder)",
    )
    args = p.parse_args()
    if not args.table.is_file():
        p.error(f"Missing {args.table}")
    rows = read(args.table)
    rounds = Rounds(rows)
    out = HERE / "figures"
    out.mkdir(exist_ok=True)
    for name, draw in FIGURES.items():
        fig = draw(rows, rounds)
        if fig is None:
            (out / name).unlink(missing_ok=True)
            print(f"figures/{name}: nothing in the table to draw")
            continue
        save(fig, out / name)
        print(f"figures/{name}")


if __name__ == "__main__":
    main()
