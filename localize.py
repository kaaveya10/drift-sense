"""
localize.py
Locates the 100x reference pattern inside the 10x search image.
Returns the (x, y) centre of the best matching region.

Usage:
    python localize.py                        # runs on full manifest
    python localize.py --pair 5               # runs on one specific pair
"""

import os
import sys
import csv
import time
import argparse
import numpy as np
import cv2

# ── Core localization function ─────────────────────────────────────────────────

def localize(reference_img, search_img, scale_ratio=10.0):
    """
    Multi-scale template matching with profile verification.
    """

    def edge_enhance(img):
        sobelx = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(img.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
        magnitude = np.sqrt(sobelx**2 + sobely**2)
        return cv2.normalize(magnitude, None, 0, 255,
                             cv2.NORM_MINMAX).astype(np.uint8)

    def row_profile(img):
        """Average pixel value per row — captures gate bar positions."""
        return img.mean(axis=1)

    def profile_similarity(prof1, prof2):
        """Normalized cross-correlation of two 1D profiles."""
        if len(prof1) != len(prof2):
            return 0.0
        p1 = prof1 - prof1.mean()
        p2 = prof2 - prof2.mean()
        denom = (np.linalg.norm(p1) * np.linalg.norm(p2))
        if denom < 1e-6:
            return 0.0
        return float(np.dot(p1, p2) / denom)

    search_edge   = edge_enhance(search_img)
    search_centre = np.array([search_img.shape[1] / 2,
                               search_img.shape[0] / 2])

    # Downscale reference at nominal scale for profile comparison
    ref_small = cv2.resize(reference_img,
                           (300, 300),
                           interpolation=cv2.INTER_AREA)
    ref_profile = row_profile(ref_small)

   # Reference now covers 300px physical area displayed at 1000px
    # So effective scale = 1000/300 ≈ 3.33 relative to search image
    # But search covers 1000px physical at 1000px = 1:1
    # Template should be 300px in search image coordinates
    scale_candidates = [2.9, 3.0, 3.1, 3.2, 3.3, 3.4, 3.5]

    best_score  = -float('inf')
    best_x, best_y = 500, 500
    best_conf   = 0.0

    for scale in scale_candidates:
        template_size = int(round(reference_img.shape[0] / scale))
        if template_size < 10:
            continue

        template = cv2.resize(reference_img,
                              (template_size, template_size),
                              interpolation=cv2.INTER_AREA)
        template_edge = edge_enhance(template)

        result_edge = cv2.matchTemplate(search_edge, template_edge,
                                        cv2.TM_CCOEFF_NORMED)
        result_raw  = cv2.matchTemplate(search_img, template,
                                        cv2.TM_CCOEFF_NORMED)

        if result_edge.shape != result_raw.shape:
            continue

        result = 0.7 * result_edge + 0.3 * result_raw
        _, max_val, _, _ = cv2.minMaxLoc(result)

        # Get top 20 candidate locations
        flat_indices = np.argsort(result.ravel())[::-1][:20]
        rows_idx, cols_idx = np.unravel_index(flat_indices, result.shape)

        half_t = template_size // 2

        for row, col in zip(rows_idx, cols_idx):
            match_score = float(result[row, col])
            if match_score < max_val - 0.05:
                break

            # Extract the matched region from search image
            y1 = max(0, row)
            y2 = min(search_img.shape[0], row + template_size)
            x1 = max(0, col)
            x2 = min(search_img.shape[1], col + template_size)
            region = search_img[y1:y2, x1:x2]

            # Compare row profiles — penalizes wrong gate row matches
            region_profile = row_profile(region)
            ref_prof_resized = np.interp(
                np.linspace(0, 1, len(region_profile)),
                np.linspace(0, 1, len(ref_profile)),
                ref_profile
            )
            prof_sim = profile_similarity(region_profile, ref_prof_resized)

            cx = col + half_t
            cy = row + half_t
            dist = np.sqrt((cx - search_centre[0])**2 +
                           (cy - search_centre[1])**2)
            dist_penalty = dist * 0.0005

            # Combined score: template match + profile similarity - distance
            combined = (0.5 * match_score +
                        0.4 * prof_sim +
                        0.1 * (1 - dist_penalty))

            if combined > best_score:
                best_score = combined
                best_x, best_y = cx, cy
                best_conf = max_val

    return int(best_x), int(best_y), float(best_conf)

# ── Evaluation helper ──────────────────────────────────────────────────────────

def euclidean_error(pred_x, pred_y, gt_x, gt_y):
    return np.sqrt((pred_x - gt_x)**2 + (pred_y - gt_y)**2)


# ── Main: run on full manifest ─────────────────────────────────────────────────

def run_full_evaluation(manifest_path="results/manifest.csv"):
    print(f"Running localization on: {manifest_path}")
    print("-" * 60)

    rows      = []
    errors    = []
    runtimes  = []

    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        all_rows = list(reader)

    for row in all_rows:
        pair_id = row["pair_id"]
        gt_x    = int(row["gt_x"])
        gt_y    = int(row["gt_y"])

        # Load images
        ref_img    = cv2.imread(row["ref_path"],    cv2.IMREAD_GRAYSCALE)
        search_img = cv2.imread(row["search_path"], cv2.IMREAD_GRAYSCALE)

        if ref_img is None or search_img is None:
            print(f"  Pair {pair_id}: ERROR loading images, skipping")
            continue

        # Time the localization
        t0 = time.perf_counter()
        pred_x, pred_y, conf = localize(ref_img, search_img)
        t1 = time.perf_counter()
        runtime_ms = (t1 - t0) * 1000

        err = euclidean_error(pred_x, pred_y, gt_x, gt_y)
        errors.append(err)
        runtimes.append(runtime_ms)

        # Update row
        row["pred_x"] = pred_x
        row["pred_y"] = pred_y
        rows.append(row)
        # Save overlay for first 10 pairs and any failures
        if int(pair_id) < 10 or err > 5:
            save_result_overlay(search_img, pred_x, pred_y,
                                gt_x, gt_y, int(pair_id))

        print(f"  Pair {pair_id:>3} | gt=({gt_x:3d},{gt_y:3d}) "
              f"| pred=({pred_x:3d},{pred_y:3d}) "
              f"| err={err:6.2f}px "
              f"| conf={conf:.3f} "
              f"| {runtime_ms:.1f}ms")

    # ── Metrics ────────────────────────────────────────────────────────────────
    errors = np.array(errors)
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)
    print(f"  Pairs evaluated     : {len(errors)}")
    print(f"  Mean error          : {np.mean(errors):.2f} px")
    print(f"  Median error        : {np.median(errors):.2f} px")
    print(f"  Worst-case error    : {np.max(errors):.2f} px")
    print(f"  Best-case error     : {np.min(errors):.2f} px")
    print()
    for thresh in [5, 4, 2, 1]:
        pass_rate = np.mean(errors <= thresh) * 100
        print(f"  Pass rate @{thresh}px       : {pass_rate:.1f}%")
    print()
    print(f"  Mean runtime        : {np.mean(runtimes):.1f} ms/pair")
    print(f"  Total runtime       : {np.sum(runtimes)/1000:.1f} s")
    print("=" * 60)

    # ── Save updated CSV with predictions ──────────────────────────────────────
    out_csv = "results/manifest_with_predictions.csv"
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPredictions saved to: {out_csv}")

def save_result_overlay(search_img, pred_x, pred_y, gt_x, gt_y,
                         pair_id, output_dir="results/overlays"):
    """
    Saves a visualization of the search image with predicted
    and ground truth locations marked.
    Green cross = ground truth, Red cross = prediction.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Convert grayscale to BGR for colored markers
    vis = cv2.cvtColor(search_img, cv2.COLOR_GRAY2BGR)

    # Draw ground truth (green)
    cv2.drawMarker(vis, (gt_x, gt_y),
                   color=(0, 255, 0),
                   markerType=cv2.MARKER_CROSS,
                   markerSize=30, thickness=2)

    # Draw prediction (red)
    cv2.drawMarker(vis, (pred_x, pred_y),
                   color=(0, 0, 255),
                   markerType=cv2.MARKER_CROSS,
                   markerSize=30, thickness=2)

    # Draw line between them
    cv2.line(vis, (gt_x, gt_y), (pred_x, pred_y),
             color=(0, 165, 255), thickness=1)

    err = euclidean_error(pred_x, pred_y, gt_x, gt_y)
    out_path = os.path.join(output_dir, f"overlay_{pair_id:03d}_err{err:.1f}px.png")
    cv2.imwrite(out_path, vis)

# ── Entry point ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pair", type=int, default=None,
                        help="Run on a single pair index (optional)")
    args = parser.parse_args()

    if args.pair is not None:
        # Single pair mode for quick testing
        manifest_path = "results/manifest.csv"
        with open(manifest_path, newline="") as f:
            rows = list(csv.DictReader(f))
        row = rows[args.pair]
        ref    = cv2.imread(row["ref_path"],    cv2.IMREAD_GRAYSCALE)
        search = cv2.imread(row["search_path"], cv2.IMREAD_GRAYSCALE)
        pred_x, pred_y, conf = localize(ref, search)
        gt_x, gt_y = int(row["gt_x"]), int(row["gt_y"])
        err = euclidean_error(pred_x, pred_y, gt_x, gt_y)
        print(f"Pair {args.pair}: gt=({gt_x},{gt_y}) "
              f"pred=({pred_x},{pred_y}) "
              f"error={err:.2f}px conf={conf:.3f}")
    else:
        run_full_evaluation()