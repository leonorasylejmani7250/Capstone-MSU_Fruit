# Step 1: load the labelling tools (fruit_sam2.py, in this folder) and open the clips.
import os
import sys
from pathlib import Path

PROJECT = "../data"

if not Path("fruit_sam2.py").exists() and Path("sam2_pipeline/fruit_sam2.py").exists():
    # Jupyter was started from the top of the repository instead of sam2_pipeline/
    os.chdir("sam2_pipeline")
assert Path("fruit_sam2.py").exists(), (
    "Open this notebook from the sam2_pipeline folder of the repository."
)
sys.path.insert(0, str(Path.cwd()))
import fruit_sam2 as F

F.use_project(PROJECT)
print("clips and labels:", F.DATA)
print(
    "SAM 2.1 runs on:",
    F.GPU_NAME or "the CPU, which is slow: start a session with a GPU",
)
