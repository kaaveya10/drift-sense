"""
generate_dataset.py
Generates 50 synthetic FinFET image pairs for the Drift-Sense hackathon.
- 30 pairs: Grayscale SEM-style images
- 20 pairs: RGB Optical microscopy images (bonus extension)

Usage:
    python generate_dataset.py
"""

import os
import csv
import time
import numpy as np
import cv2
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))
from pattern_generator import generate_pair, generate_pair_rgb

# ── Configuration ──────────────────────────────────────────────────────────────
NUM_GRAYSCALE = 30
NUM_RGB       = 20
NUM_PAIRS     = NUM_GRAYSCALE + NUM_RGB

OUTPUT_DIR    = "results/dataset"
CSV_PATH      = "results/manifest.csv"
BASE_SEED     = 1000

# Noise schedule for grayscale (30 pairs)
NOISE_GRAYSCALE = (
    ["low"]    * 5  +
    ["medium"] * 15 +
    ["high"]   * 10
)

# Noise schedule for RGB (20 pairs)
NOISE_RGB = (
    ["low"]    * 5  +
    ["medium"] * 10 +
    ["high"]   * 5
)

# ── Setup output folders ────────────────────────────────────────────────────────
os.makedirs(os.path.join(OUTPUT_DIR, "grayscale", "reference"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "grayscale", "search"),    exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "rgb",       "reference"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "rgb",       "search"),    exist_ok=True)

# ── CSV header ──────────────────────────────────────────────────────────────────
CSV_FIELDS = [
    "pair_id", "image_type", "seed", "noise_level",
    "ref_path", "search_path",
    "gt_x", "gt_y",
    "pred_x", "pred_y",
    "scale", "rotation",
    "ref_gamma", "search_gamma",
    "canvas_size",
    "target_x_canvas", "target_y_canvas"
]

print(f"Generating {NUM_GRAYSCALE} grayscale + {NUM_RGB} RGB pairs")
print("=" * 55)

rows = []
start_time = time.time()
pair_id = 0

# ── Generate GRAYSCALE pairs ────────────────────────────────────────────────────
print(f"\n[1/2] Generating {NUM_GRAYSCALE} Grayscale SEM pairs...")
print("-" * 55)

for i in range(NUM_GRAYSCALE):
    seed        = BASE_SEED + i
    noise_level = NOISE_GRAYSCALE[i]

    ref_img, search_img, gt_x, gt_y, meta = generate_pair(
        seed=seed, noise_level=noise_level
    )

    ref_path    = os.path.join(OUTPUT_DIR, "grayscale", "reference",
                               f"ref_{pair_id:03d}.png")
    search_path = os.path.join(OUTPUT_DIR, "grayscale", "search",
                               f"search_{pair_id:03d}.png")

    cv2.imwrite(ref_path,    ref_img)
    cv2.imwrite(search_path, search_img)

    row = {
        "pair_id"           : pair_id,
        "image_type"        : "grayscale_SEM",
        "seed"              : seed,
        "noise_level"       : noise_level,
        "ref_path"          : ref_path,
        "search_path"       : search_path,
        "gt_x"              : gt_x,
        "gt_y"              : gt_y,
        "pred_x"            : "",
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

    print(f"  GS {pair_id:03d} | seed={seed} | "
          f"noise={noise_level:6s} | gt=({gt_x},{gt_y})")
    pair_id += 1

# ── Generate RGB pairs ──────────────────────────────────────────────────────────
print(f"\n[2/2] Generating {NUM_RGB} RGB Optical pairs...")
print("-" * 55)

for i in range(NUM_RGB):
    seed        = BASE_SEED + NUM_GRAYSCALE + i
    noise_level = NOISE_RGB[i]

    ref_img, search_img, gt_x, gt_y, meta = generate_pair_rgb(
        seed=seed, noise_level=noise_level
    )

    ref_path    = os.path.join(OUTPUT_DIR, "rgb", "reference",
                               f"ref_{pair_id:03d}.png")
    search_path = os.path.join(OUTPUT_DIR, "rgb", "search",
                               f"search_{pair_id:03d}.png")

    cv2.imwrite(ref_path,    ref_img)
    cv2.imwrite(search_path, search_img)

    row = {
        "pair_id"           : pair_id,
        "image_type"        : "RGB_optical",
        "seed"              : seed,
        "noise_level"       : noise_level,
        "ref_path"          : ref_path,
        "search_path"       : search_path,
        "gt_x"              : gt_x,
        "gt_y"              : gt_y,
        "pred_x"            : "",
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

    print(f"  RGB {pair_id:03d} | seed={seed} | "
          f"noise={noise_level:6s} | gt=({gt_x},{gt_y})")
    pair_id += 1

# ── Write CSV ───────────────────────────────────────────────────────────────────
with open(CSV_PATH, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    writer.writeheader()
    writer.writerows(rows)

elapsed = time.time() - start_time
print("\n" + "=" * 55)
print(f"Done! {NUM_PAIRS} pairs in {elapsed:.1f}s")
print(f"  Grayscale SEM : {NUM_GRAYSCALE} pairs")
print(f"  RGB Optical   : {NUM_RGB} pairs")
print(f"Images saved to : {OUTPUT_DIR}")
print(f"Manifest saved  : {CSV_PATH}")
print("=" * 55)