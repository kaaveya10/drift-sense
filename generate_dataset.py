"""
generate_dataset.py
Generates 50 synthetic FinFET image pairs for the Drift-Sense hackathon.
Saves reference images, search images, and a CSV manifest.

Usage:
    python generate_dataset.py
"""

import os
import csv
import time
import numpy as np
import cv2
import sys

# Make sure Python can find our src/ module
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from pattern_generator import generate_pair

# ── Configuration ──────────────────────────────────────────────────────────────
NUM_PAIRS    = 50
OUTPUT_DIR   = "results/dataset"
CSV_PATH     = "results/manifest.csv"
BASE_SEED    = 1000   # all seeds will be BASE_SEED + pair_index

# Noise level distribution across 50 pairs
# 10 easy, 20 medium, 20 hard  →  variety for robustness analysis
NOISE_SCHEDULE = (
    ["low"]    * 10 +
    ["medium"] * 20 +
    ["high"]   * 20
)

# ── Setup output folders ────────────────────────────────────────────────────────
os.makedirs(os.path.join(OUTPUT_DIR, "reference"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "search"),    exist_ok=True)

# ── CSV header ──────────────────────────────────────────────────────────────────
CSV_FIELDS = [
    "pair_id", "seed", "noise_level",
    "ref_path", "search_path",
    "gt_x", "gt_y",
    "pred_x", "pred_y",          # filled later by localize.py
    "scale", "rotation",
    "ref_gamma", "search_gamma",
    "canvas_size",
    "target_x_canvas", "target_y_canvas"
]

# ── Generate pairs ──────────────────────────────────────────────────────────────
print(f"Generating {NUM_PAIRS} pairs → {OUTPUT_DIR}")
print("-" * 50)

rows = []
start_time = time.time()

for i in range(NUM_PAIRS):
    seed        = BASE_SEED + i
    noise_level = NOISE_SCHEDULE[i]

    # Generate the pair
    ref_img, search_img, gt_x, gt_y, meta = generate_pair(
        seed=seed,
        noise_level=noise_level
    )

    # File paths
    ref_path    = os.path.join(OUTPUT_DIR, "reference", f"ref_{i:03d}.png")
    search_path = os.path.join(OUTPUT_DIR, "search",    f"search_{i:03d}.png")

    # Save images
    cv2.imwrite(ref_path,    ref_img)
    cv2.imwrite(search_path, search_img)

    # Build CSV row
    row = {
        "pair_id"           : i,
        "seed"              : seed,
        "noise_level"       : noise_level,
        "ref_path"          : ref_path,
        "search_path"       : search_path,
        "gt_x"              : gt_x,
        "gt_y"              : gt_y,
        "pred_x"            : "",   # filled by localize.py later
        "pred_y"            : "",
        "scale"             : meta["scale"],
        "rotation"          : meta["rotation"],
        "ref_gamma"         : meta["ref_gamma"],
        "search_gamma"      : meta["search_gamma"],
        "canvas_size"       : meta["canvas_size"],
        "target_x_canvas"   : meta["target_x_canvas"],
        "target_y_canvas"   : meta["target_y_canvas"]
    }
    rows.append(row)

    print(f"  Pair {i:03d} | seed={seed} | noise={noise_level:6s} "
          f"| gt=({gt_x},{gt_y})")

# ── Write CSV ───────────────────────────────────────────────────────────────────
with open(CSV_PATH, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)

elapsed = time.time() - start_time
print("-" * 50)
print(f"Done! {NUM_PAIRS} pairs generated in {elapsed:.1f}s")
print(f"Images saved to : {OUTPUT_DIR}")
print(f"Manifest saved  : {CSV_PATH}")
