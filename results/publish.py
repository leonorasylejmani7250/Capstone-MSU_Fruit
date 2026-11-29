"""Publish the results page from this clone: commit this folder, push it, and put the
leaderboard on the round's GitHub release.

    python publish.py            publish the page of the latest training round
    python publish.py --check    say what that would do, and change nothing

It is the last step of "After a new leaderboard" in README.md and runs where the
leaderboard was made, so that a round is published from one computer and no file has to
be carried to a second one. It needs git, and gh (GitHub's command line) logged in
once: ../hpcc/README.md, step 1.

What it does, in this order. Every command that changes something is printed.

1. Stops unless the page is the one leaderboard_val.csv gives: the tables of
   RESULTS.md, the figures in figures/, and a text that names the round.
2. Commits what changed in this folder. Nothing else of the clone goes into the commit.
3. Takes in what the team pushed in the meantime, then pushes.
4. Puts leaderboard_val.csv on the round's release, which is named after the round
   (grapes_v2). A release that is not there yet is made on the commit just pushed. One
   that is there keeps its tag, and gets the table only when it holds another one.

Run again, it leaves what GitHub already has as it is.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from pathlib import Path

import leaderboard as lb
import make_tables as tables

HERE = lb.HERE
TABLE = HERE / "leaderboard_val.csv"
# Where the guides say how to log in to GitHub from the HPCC.
LOGIN = "../hpcc/README.md, step 1"
# What a release made here says under its title.
NOTES = (
    "The leaderboard of training round {}, on our labelled val clips. "
    "results/RESULTS.md in the repository explains the numbers. Models fine-tuned in "
    "the round are added from the model folder of their pipeline."
)
# What to do when GitHub turns a push down.
NO_PUSH = (
    "Stopped: git could not push. If it could not read a username, git does not use "
    "your GitHub login yet: gh auth setup-git"
)
# git and gh never stop to ask a question: a login that is missing is an error instead.
ENV = dict(
    os.environ,
    GIT_TERMINAL_PROMPT="0",
    GH_PROMPT_DISABLED="1",
    GH_NO_UPDATE_NOTIFIER="1",
)


def run(*command: str, check: bool = True) -> int:
    """Print a command and run it in this folder. One that fails stops the script."""
    print("  $", shlex.join(command), flush=True)
    code = subprocess.run(command, cwd=HERE, env=ENV).returncode
    if code and check:
        raise SystemExit(f"Stopped: that command failed (exit {code}).")
    return code


def said(*command: str) -> str | None:
    """What a command prints, without showing it. None when the command fails."""
    done = subprocess.run(command, cwd=HERE, env=ENV, capture_output=True, text=True)
    return None if done.returncode else done.stdout.strip()


def follows() -> tuple[str, str, str] | None:
    """What this clone's branch follows: the remote, the branch on it, and owner/name of
    the GitHub repository behind the remote. None when it follows nothing on GitHub.
    """
    upstream = said("git", "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}")
    if not upstream or "/" not in upstream:
        return None
    remote, branch = upstream.split("/", 1)
    url = said("git", "config", "--get", f"remote.{remote}.url") or ""
    found = re.search(r"github\.com[:/]+([^/]+/[^/]+?)(?:\.git)?/?$", url)
    return (remote, branch, found.group(1)) if found else None


def missing() -> list[str]:
    """What this clone lacks to publish from, each with what puts it right."""
    lacks = []
    if not (said("git", "config", "user.name") and said("git", "config", "user.email")):
        lacks.append(f"git has no name and address for your commits: {LOGIN}")
    if not shutil.which("gh"):
        lacks.append(
            "gh is not in this environment. It is in this folder's own: source "
            "hpcc/activate.sh, once bash hpcc/setup_env.sh has built it"
        )
    elif said("gh", "api", "user", "--jq", ".login") is None:
        lacks.append(f"gh is not logged in to GitHub: {LOGIN}")
    elif (
        said("gh", "api", "repos/{owner}/{repo}", "--jq", ".permissions.push") != "true"
    ):
        lacks.append(f"Your GitHub account may not push to {ENV['GH_REPO']}.")
    return lacks


def stale(rows: list[dict], rounds: lb.Rounds) -> list[str]:
    """What of the page is not what the table gives, each with what brings it up."""
    old = []
    page = tables.PAGE.read_text(encoding="utf-8")
    written, lines = tables.fill(page, rows, rounds)
    if written != page or None in lines.values():
        old.append(
            "The tables of RESULTS.md are not the table's: python make_tables.py"
        )
    try:
        import make_figures as figures  # here, so that --help needs no matplotlib
    except ImportError as lacking:
        raise SystemExit(
            f"This Python lacks a package of requirements.txt ({lacking}). On the "
            "HPCC: source hpcc/activate.sh"
        ) from None
    pictures = list((HERE / "figures").glob("*.png"))
    shown = [HERE / link for link in re.findall(r"\]\((figures/[\w.-]+)\)", page)]
    note = figures.drawn_from(TABLE, rounds)
    if (
        not pictures
        or any(figures.note_in(picture) != note for picture in pictures)
        or any(not picture.is_file() for picture in shown)
    ):
        old.append(
            "figures/ does not hold this table's figures: python make_figures.py"
        )
    # The text is the page without its tables, which name every round by themselves.
    a_table = tables.START.format(r"\w+") + ".*?" + tables.END
    if rounds.shown[-1] not in re.sub(a_table, "", page, flags=re.DOTALL):
        old.append(
            f"The text of RESULTS.md never names round {rounds.shown[-1]}: rewrite it "
            "for the round (README.md, step 2)"
        )
    return old


def commit(name: str, check: bool) -> bool:
    """Commit what changed in this folder: its tracked files and the figures. Says
    whether there was anything to commit.
    """
    adds = [("git", "add", "--update", "--", "."), ("git", "add", "--", "figures")]
    if check:
        would = "\n".join(said(*add[:2], "--dry-run", *add[2:]) or "" for add in adds)
        files = sorted(set(re.findall(r"'(.+)'", would)))
        print("  would commit:", ", ".join(files) if files else "nothing new")
        return bool(files)
    for add in adds:
        run(*add)
    if said("git", "diff", "--cached", "--quiet", "--", ".") is not None:
        print("  nothing new in this folder to commit")
        return False
    run("git", "commit", "--quiet", "-m", f"Results of round {name}", "--", ".")
    return True


def push(remote: str, branch: str, check: bool) -> bool:
    """Take in what the team pushed since this clone last looked, then push. Says
    whether this clone had anything GitHub lacked.
    """
    if check:
        if said("git", "fetch", "--quiet", remote, branch) is None:
            raise SystemExit(f"Stopped: git could not reach {remote}.")
        behind = int(said("git", "rev-list", "--count", "HEAD..FETCH_HEAD") or 0)
        if behind:
            commits = "1 commit" if behind == 1 else f"{behind} commits"
            print(f"  GitHub has {commits} that this clone lacks: taken in first")
        elif run("git", "push", "--dry-run", remote, f"HEAD:{branch}", check=False):
            raise SystemExit(NO_PUSH)
        return bool(said("git", "rev-list", "--max-count=1", "FETCH_HEAD..HEAD"))
    if run("git", "pull", "--rebase", "--autostash", remote, branch, check=False):
        subprocess.run(("git", "rebase", "--abort"), cwd=HERE, capture_output=True)
        raise SystemExit(
            "Stopped: what the team pushed could not be taken in. The lines above say "
            "why: CONFLICT means that a teammate changed the same lines. Nothing was "
            "pushed, and this clone is as it was before that command."
        )
    torn = said("git", "diff", "--name-only", "--diff-filter=U")
    if torn:
        print(
            "  note: edits of yours that are not in this commit did not fit on what "
            f"the team pushed: {', '.join(torn.split())}. git has marked the places in "
            "the file and kept your version in its stash (git stash list)."
        )
    if not said("git", "rev-list", "--max-count=1", "FETCH_HEAD..HEAD"):
        print("  GitHub has every commit of this clone")
        return False
    if run("git", "push", remote, f"HEAD:{branch}", check=False):
        raise SystemExit(NO_PUSH)
    return True


def release(name: str, check: bool) -> bool:
    """Put the table on the round's release: make the release, or replace its table.
    Says whether the release lacked this table.
    """
    if said("gh", "release", "view", name, "--json", "url") is None:
        if check:
            print(f"  would make release {name} with {TABLE.name}")
            return True
        run(
            *("gh", "release", "create", name, TABLE.name),
            *("--target", said("git", "rev-parse", "HEAD") or "HEAD"),
            *("--title", f"Training round {name}"),
            *("--notes", NOTES.format(name)),
        )
        return True
    with tempfile.TemporaryDirectory() as folder:
        said(
            "gh", "release", "download", name, "--pattern", TABLE.name, "--dir", folder
        )
        there = Path(folder) / TABLE.name
        same = there.is_file() and there.read_bytes() == TABLE.read_bytes()
    if same:
        print(f"  release {name} has this table")
    elif check:
        print(f"  would replace {TABLE.name} on release {name}: it holds another table")
    else:
        run("gh", "release", "upload", name, TABLE.name, "--clobber")
    return not same


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument(
        "--check",
        action="store_true",
        help="say what publishing would do, and change nothing",
    )
    check = p.parse_args().check
    if not TABLE.is_file():
        p.error(f"Missing {TABLE}")
    rows, rounds = lb.load(TABLE)
    if not rounds.shown:
        raise SystemExit("The table has no training round to name the release after.")
    name = rounds.shown[-1]

    upstream = follows()
    if not upstream:
        raise SystemExit(
            "This clone is not on a branch that follows the repository on GitHub. In "
            "the repository folder: git checkout main"
        )
    remote, branch, ENV["GH_REPO"] = upstream
    lacks = missing()
    if lacks:
        raise SystemExit(
            "Not ready to publish from this clone:\n- " + "\n- ".join(lacks)
        )
    account = said("gh", "api", "user", "--jq", ".login")
    print(f"round {name} → {ENV['GH_REPO']} ({branch}), as {account}")

    print("1. The page")
    old = stale(rows, rounds)
    if old:
        raise SystemExit("Not the page of this table yet:\n- " + "\n- ".join(old))
    print("  the tables, the figures and the text are this table's")
    newest = HERE.parent / "data" / "results" / TABLE.name
    if newest.is_file() and newest.read_bytes() != TABLE.read_bytes():
        print(
            f"  note: ../data/results/{TABLE.name} is another table than this page's. "
            "To write that one up: README.md, step 1"
        )
    print("2. The commit")
    new = commit(name, check)
    print("3. The push")
    new = push(remote, branch, check) or new
    print("4. The release")
    new = release(name, check) or new

    folder = said("git", "rev-parse", "--show-prefix") or ""
    site = f"https://github.com/{ENV['GH_REPO']}"
    if not new:
        print("GitHub has this page and this table already.")
    else:
        print("Nothing was changed: run it without --check." if check else "Published.")
    print(f"  the page:    {site}/blob/{branch}/{folder}RESULTS.md")
    print(f"  the release: {site}/releases/tag/{name}")


if __name__ == "__main__":
    main()
