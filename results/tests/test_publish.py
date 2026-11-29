"""Checks of publish.py against a stand-in for GitHub, so nothing leaves this computer.

Each check builds a small world in a temporary folder: a bare repository in GitHub's
place, a clone of it that holds a copy of this folder with a page drawn here, and a
stand-in for gh that keeps its releases in a folder and writes down every call. Then it
runs publish.py in the clone, as a person would.

Run from the results folder:

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import csv
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]  # the results folder
sys.path.insert(0, str(HERE))
tables = importlib.import_module("make_tables")

# The table of round grapes_v2 kept as it was, and the address the clone pushes to.
KEPT = HERE / "tests" / "leaderboard_grapes_v2.csv"
ADDRESS = "https://github.com/team/Capstone-MSU_Fruit.git"
# A page of its own, so that the checks do not depend on what RESULTS.md says today.
PAGE = (
    "# Results\n\nThe table of training round grapes_v2, explained.\n\n"
    "![F1 of every automatic model](figures/f1.png)\n\n"
    + "".join(
        f"{tables.START.format(name)}\n{tables.END}\n\n" for name in tables.TABLES
    )
)

# The stand-in for gh. FAKE_GH is its folder: releases/<tag>/ holds a release's files,
# calls.log every call, and the file logged_in says that somebody is logged in.
GH = r"""
import json, os, shutil, sys
from pathlib import Path

state, args = Path(os.environ["FAKE_GH"]), sys.argv[1:]
with open(state / "calls.log", "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\n")


def option(name):
    return args[args.index(name) + 1]


if args[0] == "api":
    if not (state / "logged_in").exists():
        sys.exit("To get started with GitHub CLI, please run: gh auth login")
    may_push = not (state / "read_only").exists()
    print("sparty" if args[1] == "user" else str(may_push).lower())
elif args[0] == "release":
    verb, release = args[1], state / "releases" / args[2]
    if release.is_dir() == (verb == "create"):
        sys.exit("release exists" if verb == "create" else "release not found")
    if verb == "view":
        print(json.dumps({"url": "https://github.com/" + os.environ["GH_REPO"]}))
    elif verb == "download":
        if not (release / option("--pattern")).is_file():
            sys.exit("no assets match the file pattern")
        shutil.copy(release / option("--pattern"), option("--dir"))
    else:
        release.mkdir(parents=True, exist_ok=True)
        if verb == "create":
            (release / "made on").write_text(option("--target"))
        shutil.copy(args[3], release)
"""


def rewrite(table: Path, change) -> None:
    """Write a table again after a function has changed its lines."""
    with open(table, encoding="utf-8", newline="") as f:
        lines = list(csv.DictReader(f))
    columns = list(lines[0])
    with open(table, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(change(lines))


def another_score(lines: list[dict]) -> list[dict]:
    """The table with the F1 of its first automatic model one point up."""
    line = next(x for x in lines if x["F1"])
    line["F1"] = str(float(line["F1"]) + 1)
    return lines


def later_round(lines: list[dict]) -> list[dict]:
    """The table with every grapes_v2 line once more, as round grapes_v10."""
    return lines + [
        dict(x, model=x["model"].replace("grapes_v2", "grapes_v10"))
        for x in lines
        if "grapes_v2" in x["model"]
    ]


@unittest.skipIf(
    os.name == "nt" or not shutil.which("git"), "needs git and a Unix shell"
)
class Publishing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            importlib.import_module("matplotlib")
        except ImportError as missing:
            raise unittest.SkipTest(f"needs matplotlib: {missing}") from missing
        # This folder with the page of the kept table, drawn once for every check.
        # matplotlib keeps its settings and its list of fonts in a folder of the checks,
        # so that every run here draws alike whatever this computer's own settings are.
        cls.kept = tempfile.TemporaryDirectory()
        cls.drawing = dict(os.environ, MPLCONFIGDIR=str(Path(cls.kept.name) / "mpl"))
        cls.folder = Path(cls.kept.name) / "results"
        shutil.copytree(HERE, cls.folder, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(KEPT, cls.folder / "leaderboard_val.csv")
        (cls.folder / "RESULTS.md").write_text(PAGE, encoding="utf-8")
        cls.draw(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.kept.cleanup()

    @classmethod
    def draw(cls, folder: Path) -> None:
        """Make a folder's figures and tables the ones its table gives, with the two
        scripts, as a person would.
        """
        for script in ("make_figures.py", "make_tables.py"):
            subprocess.run(
                (sys.executable, script),
                cwd=folder,
                env=cls.drawing,
                check=True,
                capture_output=True,
            )

    def setUp(self):
        """GitHub's stand-in, a clone that follows it, and the stand-in for gh."""
        world = tempfile.TemporaryDirectory()
        self.addCleanup(world.cleanup)
        self.world = Path(world.name)
        self.github = self.world / "github.git"
        self.clone = self.world / "clone"
        self.results = self.clone / "results"
        self.gh = self.world / "gh"
        (self.gh / "releases").mkdir(parents=True)
        (self.gh / "logged_in").touch()
        # Two folders for the PATH: one with git and the stand-in for gh, one with git
        # alone. Nothing else of this computer is on it, least of all a real gh.
        for name in ("with_gh", "without_gh"):
            (self.world / name).mkdir()
            (self.world / name / "git").symlink_to(shutil.which("git"))
        tool = self.world / "with_gh" / "gh"
        tool.write_text(f"#!{sys.executable}\n{GH}", encoding="utf-8")
        tool.chmod(0o755)
        self.env = dict(
            self.drawing,
            HOME=str(self.world),
            XDG_CONFIG_HOME=str(self.world / "config"),
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            FAKE_GH=str(self.gh),
            PATH=str(self.world / "with_gh"),
        )
        self.git("init", "--quiet", "--bare", str(self.github), cwd=self.world)
        self.git("symbolic-ref", "HEAD", "refs/heads/main", cwd=self.github)
        self.git("clone", "--quiet", str(self.github), str(self.clone), cwd=self.world)
        self.git("symbolic-ref", "HEAD", "refs/heads/main")
        # The clone knows GitHub by its address; git reaches the stand-in behind it.
        self.git("config", "remote.origin.url", ADDRESS)
        self.git("config", f"url.{self.github}.insteadOf", ADDRESS)
        self.git("config", "user.name", "Sparty Spartan")
        self.git("config", "user.email", "sparty@example.com")
        shutil.copytree(self.folder, self.results)
        for name, text in {
            "README.md": "The repository.",
            "LABELLING.md": "How to label.",
            ".gitignore": "__pycache__/",
        }.items():
            (self.clone / name).write_text(text + "\n", encoding="utf-8")
        self.git("add", "--all")
        self.git("commit", "--quiet", "-m", "The repository")
        self.git("push", "--quiet", "--set-upstream", "origin", "main")

    def git(self, *command: str, cwd: Path | None = None) -> str:
        """Run git in the clone, or in another folder: what it printed."""
        done = subprocess.run(
            ("git", *command),
            cwd=cwd or self.clone,
            env=self.env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.strip()

    def publish(self, *options: str, path: str = "with_gh") -> tuple[int, str]:
        """Run publish.py in the clone: its exit code and everything it printed."""
        done = subprocess.run(
            (sys.executable, "publish.py", *options),
            cwd=self.results,
            env=dict(self.env, PATH=str(self.world / path)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return done.returncode, done.stdout

    def write(self, text: str, page: str = "results/RESULTS.md") -> None:
        """Add a line to a file of the clone."""
        with open(self.clone / page, "a", encoding="utf-8") as f:
            f.write(text + "\n")

    def teammate_pushes(self, page: str, text: str) -> None:
        """A commit on GitHub that the clone does not have yet."""
        mate = self.world / "mate"
        self.git("clone", "--quiet", str(self.github), str(mate), cwd=self.world)
        with open(mate / page, "a", encoding="utf-8") as f:
            f.write(text + "\n")
        identity = ("-c", "user.name=Mate", "-c", "user.email=mate@example.com")
        self.git(*identity, "commit", "--quiet", "--all", "-m", "A change", cwd=mate)
        self.git("push", "--quiet", "origin", "main", cwd=mate)

    def on_github(self) -> list[str]:
        """The commits of GitHub's main, newest first: who made each and its title."""
        return self.git("log", "--format=%an: %s", "main", cwd=self.github).splitlines()

    def releases(self) -> list[str]:
        """The releases the stand-in for gh holds."""
        return sorted(os.listdir(self.gh / "releases"))

    def calls(self, verb: str) -> list[list[str]]:
        """What the stand-in for gh was asked to do with a release."""
        asked = (self.gh / "calls.log").read_text(encoding="utf-8").splitlines()
        return [a for a in map(json.loads, asked) if a[:2] == ["release", verb]]

    def test_check_then_publish_then_nothing_left(self):
        self.write("A sentence added to the page.")

        code, said = self.publish("--check")
        self.assertEqual(code, 0, said)
        self.assertIn("would commit: results/RESULTS.md", said)
        self.assertIn("would make release grapes_v2", said)
        self.assertEqual(self.on_github(), ["Sparty Spartan: The repository"])
        self.assertEqual(self.git("log", "--format=%s"), "The repository")
        self.assertEqual(self.git("status", "--porcelain"), "M results/RESULTS.md")
        self.assertEqual(self.releases(), [])

        code, said = self.publish()
        self.assertEqual(code, 0, said)
        self.assertIn("Published.", said)
        self.assertEqual(
            self.on_github()[0], "Sparty Spartan: Results of round grapes_v2"
        )
        changed = self.git("show", "--format=", "--name-only", "main", cwd=self.github)
        self.assertEqual(changed, "results/RESULTS.md")
        release = self.gh / "releases" / "grapes_v2"
        table = (release / "leaderboard_val.csv").read_bytes()
        self.assertEqual(table, KEPT.read_bytes())
        pushed = self.git("rev-parse", "main", cwd=self.github)
        self.assertEqual((release / "made on").read_text(), pushed)

        code, said = self.publish()
        self.assertEqual(code, 0, said)
        self.assertIn("GitHub has this page and this table already.", said)
        self.assertEqual(len(self.on_github()), 2)
        self.assertEqual(len(self.calls("create")), 1)
        self.assertEqual(self.calls("upload"), [])

    def test_a_page_that_is_not_the_tables_is_not_published(self):
        rewrite(self.results / "leaderboard_val.csv", another_score)
        code, said = self.publish()
        self.assertNotEqual(code, 0, said)
        self.assertIn("python make_tables.py", said)
        self.assertIn("python make_figures.py", said)
        self.assertEqual(self.on_github(), ["Sparty Spartan: The repository"])
        self.assertEqual(self.releases(), [])

    def test_the_text_has_to_name_the_round(self):
        rewrite(self.results / "leaderboard_val.csv", later_round)
        self.draw(self.results)
        code, said = self.publish()
        self.assertNotEqual(code, 0, said)
        self.assertIn("never names round grapes_v10", said)
        self.assertEqual(len(self.on_github()), 1)

        self.write("Now the table of training round grapes_v10.")
        code, said = self.publish()
        self.assertEqual(code, 0, said)
        self.assertEqual(
            self.on_github()[0], "Sparty Spartan: Results of round grapes_v10"
        )
        self.assertEqual(self.releases(), ["grapes_v10"])

    def test_what_the_team_pushed_is_taken_in(self):
        self.teammate_pushes("LABELLING.md", "A teammate's line.")
        self.write("An edit that is not for this commit.", page="README.md")
        self.write("A sentence added to the page.")
        code, said = self.publish()
        self.assertEqual(code, 0, said)
        self.assertEqual(
            self.on_github(),
            [
                "Sparty Spartan: Results of round grapes_v2",
                "Mate: A change",
                "Sparty Spartan: The repository",
            ],
        )
        self.assertEqual(self.git("status", "--porcelain"), "M README.md")

    def test_an_edit_outside_the_commit_that_does_not_fit_is_reported(self):
        self.teammate_pushes("README.md", "A teammate's line.")
        self.write("An edit that is not for this commit.", page="README.md")
        self.write("A sentence added to the page.")
        code, said = self.publish()
        self.assertEqual(code, 0, said)
        self.assertIn("did not fit on what the team pushed: README.md", said)
        self.assertEqual(
            self.on_github()[0], "Sparty Spartan: Results of round grapes_v2"
        )
        self.assertIn(
            "An edit that is not for this commit.", self.git("stash", "show", "-p")
        )

    def test_a_teammates_change_to_the_same_lines_stops_it(self):
        self.teammate_pushes("results/RESULTS.md", "A teammate's last line.")
        self.write("My own last line.")
        code, said = self.publish()
        self.assertNotEqual(code, 0, said)
        self.assertIn("Nothing was pushed", said)
        self.assertEqual(self.on_github()[0], "Mate: A change")
        self.assertEqual(
            self.git("log", "--format=%s", "-1"), "Results of round grapes_v2"
        )
        self.assertEqual(self.git("status", "--porcelain"), "")
        self.assertFalse(list((self.clone / ".git").glob("rebase-*")))
        self.assertEqual(self.releases(), [])

    def test_a_release_that_holds_another_table_gets_this_one(self):
        release = self.gh / "releases" / "grapes_v2"
        release.mkdir()
        (release / "leaderboard_val.csv").write_text("model\n", encoding="utf-8")
        code, said = self.publish()
        self.assertEqual(code, 0, said)
        self.assertEqual(self.calls("create"), [])
        self.assertEqual(len(self.calls("upload")), 1)
        table = (release / "leaderboard_val.csv").read_bytes()
        self.assertEqual(table, KEPT.read_bytes())

    def test_what_a_clone_lacks_is_named_and_nothing_is_published(self):
        self.write("A sentence added to the page.")
        code, said = self.publish(path="without_gh")
        self.assertNotEqual(code, 0, said)
        self.assertIn("gh is not in this environment", said)

        (self.gh / "logged_in").unlink()
        self.git("config", "--unset", "user.email")
        code, said = self.publish()
        self.assertNotEqual(code, 0, said)
        self.assertIn("gh is not logged in", said)
        self.assertIn("git has no name and address", said)
        (self.gh / "logged_in").touch()
        self.git("config", "user.email", "sparty@example.com")

        (self.gh / "read_only").touch()
        code, said = self.publish()
        self.assertNotEqual(code, 0, said)
        self.assertIn("may not push", said)
        (self.gh / "read_only").unlink()

        self.git("checkout", "--quiet", "--detach")
        code, said = self.publish()
        self.assertNotEqual(code, 0, said)
        self.assertIn("not on a branch that follows", said)

        self.assertEqual(self.on_github(), ["Sparty Spartan: The repository"])
        self.assertEqual(self.releases(), [])


if __name__ == "__main__":
    unittest.main()
