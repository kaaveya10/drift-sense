# Drift-Sense: AI-Powered Navigation-Error Recovery for Wafer Inspection Tools
## SEMICON India Hackathon 2026 — Applied Materials Problem Statement

---

## Project Structure

---

## Environment Setup

**Requirements:** Python 3.9–3.11, Windows/Linux/Mac

```bash
# Clone or download the repository
cd drift-sense

# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux/Mac

# Install dependencies
pip install -r requirements.txt
```

---

## How to Run

### Step 1: Generate the dataset (50 image pairs)
```bash
python generate_dataset.py
```
Output: `results/dataset/reference/` and `results/dataset/search/` folders + `results/manifest.csv`

### Step 2: Run localization on all pairs
```bash
python localize.py
```
Output: Results summary printed to terminal + `results/manifest_with_predictions.csv` + `results/overlays/`

### Step 3: Run on a single pair (for quick testing)
```bash
python localize.py --pair 5
```

---

## Input / Output Convention

| Item | Specification |
|---|---|
| Reference image | 1000×1000 grayscale PNG (100x magnification view) |
| Search image | 1000×1000 grayscale PNG (10x magnification view) |
| Scale relationship | Nominal 10:1 (tested 9:1 to 11:1) |
| Output | (x, y) centre coordinates in search-image pixels |
| Coordinate origin | Top-left corner; x increases right, y increases down |
| Multiple matches | Select match closest to search-image centre (500, 500) |

---

## Approach Summary

**Pattern:** Synthetic FinFET structures with fins (vertical lines),
gate bars (horizontal bars), contact holes, and metal routing segments.
Contact hole density varies per gate row (seed-controlled) to break
periodic repetition and create locally unique landmarks.

**Degradation:** Three SEM-style noise levels applied:
- Gaussian blur (beam spot size simulation)
- Shot noise (electron counting noise)
- Gamma/contrast variation (charging effects)

**Localization:** Multi-scale edge-enhanced template matching:
1. Downscale reference image to search image scale (~3.3x)
2. Apply Sobel edge detection to both images
3. Weighted combination of edge match + raw pixel match
4. Row profile similarity verification
5. Pick best candidate closest to search image centre
6. Histogram equalization (grayscale only) to fix gamma mismatch
7. Green channel weighting (RGB: 50% gray + 50% green channel)

**Results on 50 pairs (30 Grayscale SEM + 20 RGB Optical):**

Grayscale SEM (Primary Task):
- Mean error: 0.78px
- Pass rate @5px: 100%
- Pass rate @2px: 100%
- Pass rate @1px: 80%

RGB Optical (Bonus Extension):
- Mean error: 40.81px
- Median error: 1.21px
- Pass rate @5px: 85%
- Pass rate @2px: 85%

Combined (50 pairs):
- Pass rate @5px: 94%
- Pass rate @2px: 94%
- Mean runtime: ~950ms/pair

---

## Dataset Details

| Parameter | Value |
|---|---|
| Total pairs | 50 (30 grayscale + 20 RGB) |
| Noise: low / medium / high | GS: 5/15/10 — RGB: 5/10/5 |
| Image size | 1000×1000 pixels, grayscale |
| Scale ratio | 10:1 nominal |
| Rotation | 0° (robustness tested at ±1–2°) |
| Structure type | FinFET (fins + gates + contacts + routing) |

---

## References

1. Asenov et al., "Simulation of Statistical Variability in Nano-MOSFETs"
   IEEE Transactions on Electron Devices, 2008.
2. Smith & Sandhu, "Scanning Electron Microscopy in Semiconductor Inspection"
   SPIE Proceedings, 2019.
3. Intel Corporation, "FinFET Technology Overview" — public technical disclosure.