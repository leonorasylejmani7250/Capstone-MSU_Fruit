"""What the labelling tools may change, and what they may not.

Usage, from the sam2_pipeline folder with the environment active:

    python -m unittest discover -s tests

No GPU and no model is needed: the dataset is 24 small clips made here, in a temporary
folder, in every state a clip can be in (done with clusters, done without any, drafted
by a model, begun by a teammate, not started). The tests check that

  - opening the labelling screen changes no file, and that it opens on the first clip
    that is not done and that no teammate has begun;
  - drafting fills only the clips without labels: every file of a drafted or a done
    clip stays byte for byte as it was;
  - drafting leaves a clip alone that someone begins to label in the meantime.

Ends with OK after a few seconds.
"""

import contextlib
import hashlib
import importlib
import io
import json
import os
import shutil
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

import cv2
import numpy as np

PIPELINE = Path(__file__).resolve().parents[1]  # sam2_pipeline/
sys.path.insert(0, str(PIPELINE))
os.environ.setdefault("TQDM_DISABLE", "1")  # no progress bars between the dots
F = importlib.import_module("fruit_sam2")

FRAMES, H, W = 4, 64, 96
# video → (split, the state of each of its clips)
VIDEOS = {
    "row1.mp4": ("val", ["done", "done", "done", "done"]),
    "row2.mp4": ("val", ["done", "done", "draft", "none"]),
    "row3.mp4": ("train", ["done", "done", "empty", "begun"]),
    "row4.mp4": ("train", ["done", "done", "done", "empty"]),
    "row5.mp4": ("train", ["draft", "draft", "none", "none"]),
    "row6.mp4": ("train", ["none", "none", "none", "none"]),
}


def files(root):
    """sha256 of every file under root."""
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(Path(root).rglob("*"))
        if p.is_file()
    }


def quiet(function, *args, **kwargs):
    """Call a function that prints, and return (its result, what it printed)."""
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        result = function(*args, **kwargs)
    return result, said.getvalue()


class Square(F.Model):
    """Stands in for the detector and SAM 2.1: one square in every frame."""

    tracks, needs_prompts = True, False

    def __init__(self, meanwhile=None):
        self.ran, self.meanwhile = [], meanwhile
        self.last_prompts = [dict(obj=1, frame=0, box=[8.0, 8.0, 40.0, 40.0])]

    def prepare(self):
        pass

    def predict(self, clip, prompts=None):
        self.ran.append(clip.name)
        if self.meanwhile:
            self.meanwhile(clip.name)
        ids = np.zeros((len(clip), *clip.hw), np.uint16)
        ids[:, 8:40, 8:40] = 1
        return ids


class Labelling(unittest.TestCase):
    def setUp(self):
        warnings.simplefilter("ignore", ResourceWarning)
        self.tmp = tempfile.mkdtemp()
        F.use_project(Path(self.tmp) / "project")
        self.shown = []
        F.display = self.shown.append  # what a notebook would show under the cell
        rng = np.random.default_rng(0)
        for video, (split, states) in VIDEOS.items():
            for i, state in enumerate(states):
                name = f"{Path(video).stem}_t{i * 10000:07d}"
                (F.IMG / name).mkdir(parents=True)
                ids = np.zeros((FRAMES, H, W), np.uint16)
                for t in range(FRAMES):
                    img = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
                    cv2.imwrite(str(F.IMG / name / f"{t:05d}.jpg"), img)
                    ids[t, 10:30, 10 + 4 * t : 30 + 4 * t] = 1
                    ids[t, 35:55, 50:80] = 2
                F.set_meta(name, source=video, start_s=10.0 * i, split=split)
                if state == "none":
                    continue
                clip = F.Clip(name)
                clip.save_labels(np.zeros_like(ids) if state == "empty" else ids)
                if state in ("done", "empty"):
                    F.set_meta(name, status="done", by="ana")
                else:
                    F._save_prompts(
                        name, [dict(obj=1, frame=0, box=[10.0, 10, 30, 30])]
                    )
                    F.set_meta(name, status="draft")
                    if state == "begun":
                        F.set_meta(name, by="ben")
        self.table = F.clips_table().set_index("clip")
        self.before = files(F.DATA)
        self.meta = json.loads((F.DATA / "clips.json").read_text())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def opened_on(self):
        """The clip the labelling screen shows: the value of its clip menu."""
        return self.shown[-1].children[0].value

    def test_progress_counts(self):
        t = F.label_progress()
        self.assertEqual(list(t.index), ["val", "train"])
        self.assertEqual(list(t.columns), ["to do", "draft", "done", "clips"])
        self.assertEqual(t.loc["val"].tolist(), [1, 1, 6, 8])
        self.assertEqual(t.loc["train"].tolist(), [6, 3, 7, 16])

    def test_opening_the_screen_changes_no_file(self):
        F.label()
        F.label("row1_t0000000")
        self.assertEqual(files(F.DATA), self.before)

    def test_the_screen_opens_on_the_first_clip_that_is_not_done(self):
        F.label()
        self.assertEqual(self.opened_on(), "row2_t0020000")  # val first: its draft
        F.set_meta("row2_t0020000", by="ben")  # a teammate has begun it
        F.label()
        self.assertEqual(self.opened_on(), "row2_t0030000")
        F.label("row4_t0000000")  # a clip asked for by name
        self.assertEqual(self.opened_on(), "row4_t0000000")

    def test_drafts_fill_only_the_clips_without_labels(self):
        none = sorted(self.table.index[self.table["labels"] == "none"])
        model = Square()
        quiet(F.draft_labels, model)
        self.assertEqual(sorted(model.ran), none)
        after = files(F.DATA)
        for path, digest in self.before.items():
            if path != "clips.json":
                self.assertEqual(after[path], digest, path)
        meta = json.loads((F.DATA / "clips.json").read_text())
        for name, was in self.meta.items():
            if name in none:
                self.assertEqual(meta[name]["status"], "draft")
            else:
                self.assertEqual(meta[name], was)
        again = Square()
        quiet(F.draft_labels, again)
        self.assertEqual(again.ran, [])

    def test_a_clip_begun_meanwhile_is_left_alone(self):
        none = [
            n for n in F.clips_table()["clip"] if self.table.loc[n, "labels"] == "none"
        ]
        theirs = np.zeros((FRAMES, H, W), np.uint16)
        theirs[:, 40:60, 60:90] = 5

        def teammate(now):
            if now == none[0]:  # while the model is on the first clip
                F.Clip(none[1]).save_labels(theirs)
                F.set_meta(none[1], status="draft", by="ben")

        _, said = quiet(F.draft_labels, Square(meanwhile=teammate))
        self.assertTrue(np.array_equal(F.Clip(none[1]).labels(), theirs))
        self.assertIn("1 clip(s) were left as they are", said)


if __name__ == "__main__":
    unittest.main()
