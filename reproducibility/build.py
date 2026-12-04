"""Write MSU_FRUIT_all_guides.md: the guides of this repository as one file.

    python build.py
        writes the file from the guides of the last commit
    python build.py --check
        says whether the file is still the one the guides give

The file's header names the commit its guides were read from. So after changing a guide:
commit the change, run this script, commit the file.

Each guide becomes one section. Its headings go one level down, a link to another of
the guides becomes a link inside the file, and a link to any other file of the
repository becomes a link to it on GitHub. Needs git and no Python package.
"""

from __future__ import annotations

import argparse
import posixpath
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
FILE = HERE / "MSU_FRUIT_all_guides.md"
ON_GITHUB = "https://github.com/leonorasylejmani7250/Capstone-MSU_Fruit"

# The guides in the order of the file: path, title of its section, the section's anchor,
# and whether it is a pipeline's guide, whose paths start in the pipeline's folder.
GUIDES = [
    ("hpcc/README.md", "HPCC instructions", "hpcc-instructions", False),
    ("LABELLING.md", "Labelling guide", "labelling-guide", False),
    ("sam2_pipeline/README.md", "SAM 2.1 pipeline", "sam-21-pipeline", True),
    ("sam3_pipeline/README.md", "SAM 3 pipeline", "sam-3-pipeline", True),
    ("sam3_1_pipeline/README.md", "SAM 3.1 pipeline", "sam-31-pipeline", True),
    ("yolo26_pipeline/README.md", "YOLO26 pipeline", "yolo26-pipeline", True),
    ("yolo11_pipeline/README.md", "YOLO11 pipeline", "yolo11-pipeline", True),
    ("ADDING_A_MODEL.md", "How to add a model", "how-to-add-a-model", False),
]
PATHS = [path for path, *_ in GUIDES]
ANCHORS = {path: anchor for path, _, anchor, _ in GUIDES}
# A sentence a teammate added to the file by hand on 15 November. It is kept, at the end
# of the first paragraph of these two sections.
ACCESS = "**MUST HAVE HUGGING FACE ACCESS TO THE GATED REPO TO RUN**"
ADDED = {"sam3_pipeline/README.md": ACCESS, "sam3_1_pipeline/README.md": ACCESS}
LINK = re.compile(r"\]\(([^)\s]+)\)")


def git(*arguments: str) -> str:
    """What a git command prints, run in the repository. Stops with git's own words
    when the command fails, such as for a commit this clone does not have.
    """
    done = subprocess.run(
        ["git", "-C", str(REPO), *arguments], capture_output=True, text=True
    )
    if done.returncode:
        raise SystemExit(f"git {' '.join(arguments[:2])} failed: {done.stderr.strip()}")
    return done.stdout


def relink(line: str, guide: str) -> str:
    """The line with its links made to work from the one file."""

    def target(found: re.Match) -> str:
        link = found.group(1)
        if re.match(r"[a-z]+:", link) or link.startswith("#"):
            return found.group(0)  # a web address, or a place in the same guide
        path, _, place = link.partition("#")
        path = posixpath.normpath(posixpath.join(posixpath.dirname(guide), path))
        if path in ANCHORS:
            return f"](#{place or ANCHORS[path]})"
        return f"]({ON_GITHUB}/blob/main/{path}{'#' + place if place else ''})"

    return LINK.sub(target, line)


def section(text: str, guide: str) -> str:
    """A guide as a section: without its title, headings one level down, links made to
    work. Lines of a code block stay as they are.
    """
    lines, in_code, has_title, first_paragraph = [], False, True, True
    for line in text.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        elif not in_code:
            if has_title and line.startswith("# "):
                has_title = False
                continue
            if re.match(r"#{1,5} ", line):
                line = "#" + line
            line = relink(line, guide)
            if first_paragraph and line.strip() and guide in ADDED:
                line, first_paragraph = f"{line} {ADDED[guide]}", False
        lines.append(line)
    return "\n".join(lines).strip("\n")


def build(commit: str) -> str:
    """The whole file, from the guides as they are in a commit."""
    short = git("rev-parse", "--short=7", commit).strip()
    jumps = ", ".join(
        f"[{title[:-9]}](#{ANCHORS[path]})"
        for path, title, _, pipeline in GUIDES
        if pipeline
    )
    parts = [
        "# MSU FRUIT: HPCC instructions, labelling guide and pipeline guide",
        f"The guides on `main` of [Capstone-MSU_Fruit]({ON_GITHUB}) (commit `{short}`)"
        " as one file, in this order:",
        "",
        "1. [HPCC instructions](#hpcc-instructions): the whole workflow on the MSU"
        " HPCC, from logging in to the cluster counts",
        "2. [Labelling guide](#labelling-guide)",
        f"3. The pipelines, one at a time: {jumps}",
        "4. [How to add a model](#how-to-add-a-model): a new model on the leaderboard,"
        " beside these",
        "",
        "A link from one of these guides to another jumps inside this file. Links to"
        " the guides that are not in it (`data/README.md`, the laptop `INSTALL.md`"
        " guides, the `model/` READMEs) open on GitHub.",
    ]
    for path, title, _, pipeline in GUIDES:
        note = f"*From `{path}`."
        if pipeline:
            folder = posixpath.dirname(path)
            note += f' "This folder" is `{folder}/`; paths such as `model/` and'
            note += " `../data/` start there."
        text = section(git("show", f"{commit}:{path}"), path)
        parts += ["", "---", "", f"## {title}", "", note + "*", "", text]
    return "\n".join(parts) + "\n"


def changed(since: str, until: list[str]) -> list[str]:
    """The guides that differ between a commit and another one, or the files on disk."""
    return git("diff", "--name-only", since, *until, "--", *PATHS).split()


def check() -> bool:
    """Say whether the file is the one the guides give. True when it is."""
    text = FILE.read_text(encoding="utf-8")
    named = re.search(r"\(commit `(\w+)`\)", text)
    if not named or text != build(named[1]):
        print(f"{FILE.name} is not what this script writes: python build.py")
        return False
    later = changed(named[1], ["HEAD"]) + changed("HEAD", [])
    if later:
        print(f"{FILE.name} is from commit {named[1]}. Changed since:")
        print("\n".join(f"  {path}" for path in dict.fromkeys(later)))
        print("Commit the guides, then: python build.py")
        return False
    print(f"{FILE.name} is up to date with the guides (commit {named[1]})")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--check", action="store_true", help="only say if the file is current"
    )
    args = p.parse_args()
    if args.check:
        raise SystemExit(0 if check() else 1)
    waiting = changed("HEAD", [])
    if waiting:
        p.error(
            "these guides have changes that are not committed: "
            + ", ".join(waiting)
            + ". Commit them first: the file names the commit its guides come from."
        )
    FILE.write_text(build("HEAD"), encoding="utf-8")
    short = git("rev-parse", "--short=7", "HEAD").strip()
    print(f"{FILE.name}: written from the guides of commit {short}")


if __name__ == "__main__":
    main()
