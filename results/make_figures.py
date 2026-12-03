"""Draw the figures of RESULTS.md from the leaderboard table.

    python make_figures.py
        reads leaderboard_val.csv in this folder
    python make_figures.py ../data/results/leaderboard_val.csv
        reads that table instead
    python make_figures.py --rounds grapes_v1 grapes_v3
        shows these training rounds, the earliest first
        → figures/*.png in this folder

The table is the one `python fruit.py evaluate` writes (../sam2_pipeline). Without
--rounds the figures show the latest three training rounds and the models that were not
trained on our clips. leaderboard.py says how a line of the table is read. The packages
are in requirements.txt.

Blue means the same thing in every figure that colours models by training round: the
palest blue is a model that was never trained on our clips, and the rounds get darker
from the earliest to the latest.

Every figure carries a note of the table and the rounds it was drawn from, which
publish.py reads to tell the figures of this table from those of an earlier one.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from PIL.PngImagePlugin import PngInfo

import leaderboard as lb
from leaderboard import Rounds, named, ranked, short

plt.switch_backend("Agg")  # files only, no window

HERE = Path(__file__).resolve().parent

INK, MUTED, GRID, AXIS, SURFACE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, PALE_BLUE, ORANGE, RED = "#257de0", "#cce3fd", "#f47230", "#ec4647"
# A model that was not trained on our clips, then the rounds shown from the earliest to
# the latest. Two rounds take the first and the last of the three blues, one round the
# last.
NO_ROUND, BLUES = "#84b9f3", ["#338ced", "#1b64be", "#0e3d7e"]
# One blue from light to dark, for a score from 0 to 100.
HEAT = LinearSegmentedColormap.from_list(
    "blues",
    ["#eef5fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac"],
)
LINE = 0.30  # inches for one model, in the figures with a model on each line
DPI = 160
TIP = dict(textcoords="offset points", va="center", fontsize=8.5)  # a number by a mark
NOTE = "Drawn from"  # the name of the note every figure carries

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "text.hinting": "no_hinting",  # the same letter shapes on every computer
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


# -------------------------------------------------------------------- the rounds


def blue(rounds: Rounds, run: str | None) -> str:
    """The blue of a training round."""
    if run is None:
        return NO_ROUND
    blues = {1: BLUES[-1:], 2: BLUES[::2]}.get(len(rounds.shown), BLUES)
    return blues[rounds.shown.index(run)]


def dot(marker: str, colour: str, label: str) -> Line2D:
    """A marker for a legend."""
    look = dict(linestyle="", markersize=8, markeredgecolor=SURFACE)
    return Line2D([], [], marker=marker, color=colour, label=label, **look)


def key(rounds: Rounds, marker: str | None = None, untrained: bool = True) -> list:
    """The legend of the rounds, as squares or as markers."""
    names = [(None, "not trained on our clips")] if untrained else []
    names += [(run, f"round {short(run)}") for run in rounds.shown]
    if marker is None:
        return [Patch(color=blue(rounds, run), label=label) for run, label in names]
    return [dot(marker, blue(rounds, run), label) for run, label in names]


def finite(values) -> list[float]:
    """The values that are numbers."""
    return [v for v in values if not math.isnan(v)]


COLUMNS = {"bias": "count bias", "truth": "labelled clusters per frame"}


def having(models: list[dict], columns: tuple, picture: str) -> list[dict]:
    """The models with a number in each of the columns. A model without one is left out
    of the figure, with a line that says so.
    """
    keep = []
    for m in models:
        missing = [COLUMNS.get(c, c) for c in columns if math.isnan(m[c])]
        if missing:
            print(
                f"figures/{picture} leaves out {named(m)}: the table has no "
                f"{' or '.join(missing)} for it"
            )
        else:
            keep.append(m)
    return keep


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


def heading(fig, title: str, subtitle: str, *legends: list, handle=1.1) -> None:
    """The title, a line under it, and a line for each legend. handle: the room for a
    legend's marker, in letter heights.
    """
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
            handlelength=handle,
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


def drawn_from(table: Path, rounds: Rounds) -> str:
    """The note for the figures of a table: which table, and which rounds are shown."""
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    return f"table sha256:{digest} rounds:{','.join(rounds.shown)}"


def note_in(picture: Path) -> str:
    """The note a figure carries. Empty for a picture that has none."""
    with Image.open(picture) as opened:
        return getattr(opened, "text", {}).get(NOTE, "")


def save(fig, path: Path, note: str = "") -> None:
    """Write the figure as a PNG with 256 colours: half the size, the same look. The
    note goes into the file, as a line of text that image viewers do not show.
    """
    drawn = io.BytesIO()
    fig.savefig(drawn, dpi=DPI)
    text = PngInfo()
    text.add_text(NOTE, note)
    picture = Image.open(drawn).convert("RGB").quantize(256)
    picture.save(path, optimize=True, pnginfo=text)
    plt.close(fig)


# --------------------------------------------------------------------------- figures


def f1(rows: list[dict], rounds: Rounds):
    """Every automatic model by F1."""
    models = ranked(rows)
    if not models:
        return None
    fig, (ax,) = figure(len(models))
    lines_axis(ax, [named(m) for m in models], (0, 100))
    bars(ax, [m["F1"] for m in models], [blue(rounds, m["run"]) for m in models])
    ax.set_xlabel("F1 (0 to 100, higher is better)")
    heading(
        fig,
        "How well each model finds the clusters by itself",
        "F1 balances two things: finding the labelled clusters, marking nothing else.",
        key(rounds),
    )
    return fig


# The least distance, in points of precision and recall, between two marks that an
# arrow joins.
ROOM = 5
SHAPES = {
    "text": ("o", "{}, asked by text"),
    "chain": ("s", "a detector in front of a model"),
    "detector": ("^", "a detector alone"),
    "model": ("D", "another model"),
}


def precision_recall(rows: list[dict], rounds: Rounds):
    """Precision against recall, with the lines of equal F1."""
    models = having(ranked(rows), ("precision", "recall"), "precision_recall.png")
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
    for lines in lb.across_rounds(models, rounds).values():
        spots = [(m["recall"], m["precision"]) for m in lines if m]
        for before, after in zip(spots, spots[1:]):
            # two marks that nearly touch leave no room for an arrow
            if math.dist(before, after) >= ROOM:
                ax.annotate("", xy=after, xytext=before, arrowprops=arrow)
    for m in models:
        # where two marks fall on the same spot, a circle lies on a square and a square
        # on a triangle, so that both show
        ax.scatter(
            m["recall"],
            m["precision"],
            s=80,
            marker=SHAPES[m["what"]][0],
            color=blue(rounds, m["run"]),
            edgecolors=SURFACE,
            linewidths=1.5,
            zorder=5 - list(SHAPES).index(m["what"]),
            clip_on=False,
        )
    best = models[0]
    spot = (best["recall"], best["precision"])
    ax.annotate(named(best), spot, xytext=(8, 6), ha="left", **TIP)
    asked = sorted({m["model"] for m in models if m["what"] == "text"}, key=lb.natural)
    used = {m["what"] for m in models}
    shapes = [
        dot(mark, MUTED, text.format(" or ".join(asked)))
        for what, (mark, text) in SHAPES.items()
        if what in used
    ]
    subtitle = "Up is fewer wrong marks, right is fewer missed clusters."
    if len(rounds.shown) > 1:
        subtitle += " An arrow goes from a model's round to its next one."
    heading(
        fig,
        "The two ways to be wrong: marking too much, finding too little",
        subtitle,
        shapes,
        key(rounds, "o"),
    )
    return fig


def marks(rows: list[dict], rounds: Rounds):
    """What each model marks in an average frame: found, missed and wrong.

    The table's precision and recall are taken over all frames together, so with the
    labelled clusters per frame (truth) and the count bias they give the three numbers:
    found = recall × truth, marked = truth + bias, wrong = marked - found. A model whose
    precision does not follow from them is left out, with a line that says so.
    """
    models = []
    for m in having(ranked(rows), ("recall", "bias", "truth"), "marks_per_frame.png"):
        m["found"] = m["recall"] / 100 * m["truth"]
        m["wrong"] = max(m["truth"] + m["bias"] - m["found"], 0.0)
        marked = m["found"] + m["wrong"]
        if marked and abs(100 * m["found"] / marked - m["precision"]) > 0.05:
            print(
                f"figures/marks_per_frame.png leaves out {named(m)}: its precision "
                "does not follow from its recall and count bias"
            )
            continue
        models.append(m)
    if not models:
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
    models = having(ranked(rows), ("bias",), "counting.png")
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
    lines_axis(b, labels, (0, max(finite(error) + [1]) * 1.2), "Count error per frame")
    bars(b, error, BLUE)
    b.set_xlabel("the average gap\nto the labelled count")
    tracks = [m["tracks"] for m in models]
    labelled = finite(m["labelled"] for m in models)[:1]
    most = max(finite(tracks) + labelled + [1])
    lines_axis(c, labels, (0, most * 1.16), "Tracks over the clips")
    bars(c, tracks, BLUE, "{:.0f}")
    c.set_xlabel("tracks the model made")
    if labelled:
        c.axvline(labelled[0], color=INK, linewidth=1)
        line = f"(the line: the {labelled[0]:.0f} labelled clusters)"
        c.set_xlabel(f"tracks the model made\n{line}")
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


# The size and the line width of the ring of an earlier round: the round before the
# latest, then the one before that. The latest round is a dot of size DOT inside them.
DOT, RINGS = 41, [(96, 1.6), (219, 1.6)]


def ring(colour: str, size: float, width: float, label: str) -> Line2D:
    """A ring for a legend."""
    look = dict(marker="o", linestyle="", markersize=size**0.5, markeredgewidth=width)
    drawn = Line2D([], [], label=label, **look)
    drawn.set(markerfacecolor=SURFACE, markeredgecolor=colour)
    return drawn


def between_rounds(rows: list[dict], rounds: Rounds):
    """Each model that was trained in two or more of the rounds shown, round by round.
    The latest round is a dot and each earlier round a ring, wider for an earlier
    round, so every round shows when a score hardly moved. The number at the end of a
    line is the latest round's.
    """
    groups = lb.across_rounds(ranked(rows), rounds)
    if not groups:
        return None
    names = list(groups)
    *earlier, last = rounds.shown
    # each earlier round with its ring, the widest ring first so the others lie on it
    rings = list(zip(earlier, RINGS[len(earlier) - 1 :: -1]))
    fig, axes = figure(len(names), panels=3, width=12.5)
    titles = {"F1": "F1", "precision": "Precision %", "recall": "Recall %"}
    for ax, (score, title) in zip(axes, titles.items()):
        lines_axis(ax, names, (0, 100), title)
        for y, name in enumerate(names):
            scores = {m["run"]: m[score] for m in groups[name] if m}
            scores = {run: v for run, v in scores.items() if not math.isnan(v)}
            if len(scores) > 1:
                ends = [min(scores.values()), max(scores.values())]
                ax.plot(ends, [y, y], color=AXIS, linewidth=2)
            for run, (size, width) in rings:
                if run in scores:
                    look = dict(facecolors=SURFACE, edgecolors=blue(rounds, run))
                    ax.scatter(
                        scores[run], y, s=size, linewidths=width, zorder=3, **look
                    )
            if last in scores:
                ax.scatter(scores[last], y, s=DOT, color=blue(rounds, last), zorder=4)
                ax.annotate(
                    f"{scores[last]:.1f}",
                    (1, y),
                    xycoords=("axes fraction", "data"),
                    xytext=(5, 0),
                    ha="left",
                    **TIP,
                )
    handles = [
        ring(blue(rounds, run), size, width, f"round {short(run)}")
        for run, (size, width) in rings
    ]
    handles.append(dot("o", blue(rounds, last), f"round {short(last)}"))
    heading(
        fig,
        "Each model from one training round to the next",
        "The same models, trained again on more labelled clips. The number is round"
        f" {short(last)}'s.",
        handles,
        handle=1.8,
    )
    return fig


def detectors(rows: list[dict], rounds: Rounds):
    """F1 of each detector alone and in front of each model."""
    columns, lines, cells = lb.detector_grid(rows)
    if not lines:
        return None

    def head(column) -> str:
        if column is None:
            return "alone"
        model, run, state = column
        return f"→ {model}\n{'round ' + short(run) if run else state}"

    def name(line) -> str:
        if line == lb.OWN_PROMPT:
            return "No detector: the model's own text prompt"
        label, run = line
        return f"{label} · {short(run)}" if run else label

    grid = np.array([[cells.get((ln, c), math.nan) for c in columns] for ln in lines])
    height = 0.75 + 0.42 * len(lines) + 0.9
    width = max(10.0, 4.0 + 1.5 * len(columns))
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.01, 1, 0.99 - 0.75 / height))
    shown = np.ma.masked_invalid(grid)
    image = ax.imshow(shown, cmap=HEAT, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(columns)), [head(c) for c in columns])
    ax.set_yticks(range(len(lines)), [name(ln) for ln in lines])
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", colors=INK)
    ax.spines["left"].set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(columns)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(lines)), minor=True)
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
        "Each detector alone, and in front of each model that follows its boxes",
        "F1. A detector finds the clusters; the model behind it outlines them and"
        " follows them through the clip.",
    )
    return fig


PROMPTS = {"box": "a box", "click": "one click"}


def prompted(rows: list[dict], rounds: Rounds):
    """The models that follow the clusters a person marked."""
    models = sorted(
        lb.prompted_lines(rows),
        key=lambda m: (lb.natural(m["model"]), m["prompt"], rounds.order(m["run"])),
    )
    if not models:
        return None
    families = sorted({m["model"] for m in models}, key=lb.natural)

    def name(m: dict) -> str:
        state = (
            named(m).split(", ", 1)[1].replace("fine-tuned on our clips", "fine-tuned")
        )
        line = f"{PROMPTS[m['prompt']]} · {state}"
        return line if len(families) == 1 else f"{m['model']} · {line}"

    labels = [name(m) for m in models]
    colours = [blue(rounds, m["run"]) for m in models]
    titles = {
        "J&F": "J&F: the average of the two",
        "J": "J: overlap with the labelled mask",
        "F": "F: how closely the outline follows",
    }
    fig, axes = figure(len(models), panels=3, width=12.5)
    for ax, (score, title) in zip(axes, titles.items()):
        lines_axis(ax, labels, (0, 100), title)
        bars(ax, [m[score] for m in models], colours)
    title = "Following the clusters a person marked on the first frame"
    if len(families) == 1:
        title = (
            f"{families[0]} following the clusters a person marked on the first frame"
        )
    heading(
        fig,
        title,
        "0 to 100, higher is better. A different scale from F1: not to be compared with"
        " the other figures.",
        key(rounds),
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


def draw(
    rows: list[dict], rounds: Rounds, out: Path, note: str = ""
) -> dict[str, bool]:
    """Draw every figure into a folder: file name → whether there was anything to draw.
    A figure the table has nothing for is not drawn, and an older file of it is removed.
    """
    out.mkdir(parents=True, exist_ok=True)
    made = {}
    for name, figure_of in FIGURES.items():
        fig = figure_of(rows, rounds)
        made[name] = fig is not None
        if fig is None:
            (out / name).unlink(missing_ok=True)
        else:
            save(fig, out / name, note)
    return made


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    lb.arguments(p)
    args = p.parse_args()
    if not args.table.is_file():
        p.error(f"Missing {args.table}")
    rows, rounds = lb.load(args.table, args.rounds)
    made = draw(rows, rounds, HERE / "figures", drawn_from(args.table, rounds))
    for name, drawn in made.items():
        print(f"figures/{name}" + ("" if drawn else ": nothing in the table to draw"))


if __name__ == "__main__":
    main()
