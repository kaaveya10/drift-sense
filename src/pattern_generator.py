import numpy as np
import cv2
import matplotlib.pyplot as plt

def create_finfet_pattern(width, height, fin_pitch=20, fin_width=6,
                           gate_pitch=140, gate_width=40, seed=None):
    """
    Draws a realistic FinFET-style pattern with local uniqueness features.
    Includes: fins, gate bars, contact holes, and metal routing segments.
    """
    rng = np.random.default_rng(seed)

    # Background substrate
    canvas = np.full((height, width), 120, dtype=np.uint8)

    # --- Fins: vertical lines with slight width variation ---
    fin_brightness = 200
    x = int(rng.integers(0, fin_pitch))
    fin_xs = []
    while x < width:
        x_end = min(x + fin_width, width)
        canvas[:, x:x_end] = fin_brightness
        fin_xs.append(x + fin_width // 2)
        x += fin_pitch

    # --- Gate bars: horizontal bars ---
    gate_brightness = 60
    gate_offset = int(rng.integers(0, gate_pitch))
    gate_ys = []
    y = gate_offset
    while y < height:
        y_end = min(y + gate_width, height)
        canvas[y:y_end, :] = gate_brightness
        gate_ys.append(y + gate_width // 2)
        y += gate_pitch

    # --- Contact holes at fin/gate intersections ---
    # Each gate row gets a UNIQUE random subset of contacts
    # This makes every gate row look different from every other
    contact_brightness = 240
    contact_radius = 3

    for gy in gate_ys:
        # Use a different probability per gate row — creates unique density pattern
        row_density = float(rng.uniform(0.2, 0.7))
        for gx in fin_xs:
            if rng.random() < row_density:
                cv2.circle(canvas, (gx, gy),
                           contact_radius,
                           int(contact_brightness), -1)

    # --- Metal routing: short horizontal segments between some contacts ---
    # These are unique per-seed and further break repetition
    metal_brightness = 180
    for gy in gate_ys:
        # Randomly connect pairs of nearby fin positions with a metal bar
        num_routes = int(rng.integers(1, max(2, len(fin_xs) // 8)))
        for _ in range(num_routes):
            start_idx = int(rng.integers(0, max(1, len(fin_xs) - 2)))
            end_idx   = min(start_idx + int(rng.integers(1, 4)), len(fin_xs) - 1)
            if start_idx < end_idx:
                x1 = fin_xs[start_idx]
                x2 = fin_xs[end_idx]
                y1 = gy - 5
                y2 = gy + 5
                canvas[y1:y2, x1:x2] = metal_brightness

    return canvas
def generate_pair(seed=None, noise_level='medium'):
    """
    Generates one reference+search image pair with ground truth coordinates.
    
    Returns:
        reference_img  : 1000x1000 grayscale image (100x magnification view)
        search_img     : 1000x1000 grayscale image (10x magnification view)
        gt_x, gt_y     : ground truth target centre in search image pixels
        metadata       : dict with all generation parameters (for CSV/manifest)
    """
    rng = np.random.default_rng(seed)

    # --- Step 1: Generate a large canvas ---
    # We make it 3000x3000 so there's plenty of room to pick
    # a target location that isn't too close to the edge
    canvas_size = 3000
    big_canvas = create_finfet_pattern(
        width=canvas_size,
        height=canvas_size,
        seed=seed
    )

    # --- Step 2: Pick a random target location ---
    # The target must be at least 500px from each edge so both crops fit
    margin = 500
    tx = int(rng.integers(margin, canvas_size - margin))
    ty = int(rng.integers(margin, canvas_size - margin))

    # --- Step 3: Create the reference image (100x magnification) ---
    # We take a small 100x100 region centred on (tx, ty)
    # and resize it UP to 1000x1000 (simulating 100x magnification)
    half_ref = 150  # capture 300x300 physical pixels → more gate bar context
    ref_crop = big_canvas[ty - half_ref : ty + half_ref,
                          tx - half_ref : tx + half_ref]
    reference_img = cv2.resize(ref_crop, (1000, 1000),
                               interpolation=cv2.INTER_LINEAR)

    # --- Step 4: Create the search image (10x magnification) ---
    # Add random offset so target doesn't always land at center (500,500)
    half_search = 500
    max_offset = 200   # target can be up to 200px away from center
    offset_x = int(rng.integers(-max_offset, max_offset))
    offset_y = int(rng.integers(-max_offset, max_offset))
    search_top_x = tx - half_search + offset_x
    search_top_y = ty - half_search + offset_y

    # Clamp so crop stays within the big canvas
    search_top_x = int(np.clip(search_top_x, 0, canvas_size - 1000))
    search_top_y = int(np.clip(search_top_y, 0, canvas_size - 1000))
    search_img = big_canvas[search_top_y : search_top_y + 1000,
                            search_top_x : search_top_x + 1000].copy()

    # --- Step 5: Calculate ground truth in search image coordinates ---
    # The target (tx, ty) in big canvas coordinates maps to:
    gt_x = tx - search_top_x   # = 500 when perfectly centred
    gt_y = ty - search_top_y   # = 500 when perfectly centred

   # --- Step 5b: Apply SEM degradation ---
    reference_img, ref_gamma = apply_sem_degradation(
        reference_img, noise_level=noise_level, seed=seed
    )
    search_img, search_gamma = apply_sem_degradation(
        search_img, noise_level=noise_level, seed=seed + 1 if seed else None
    )

    # --- Step 6: Store metadata ---
    metadata = {
        "seed"              : seed,
        "canvas_size"       : canvas_size,
        "target_x_canvas"  : tx,
        "target_y_canvas"  : ty,
        "search_top_x"     : search_top_x,
        "search_top_y"     : search_top_y,
        "gt_x"             : gt_x,
        "gt_y"             : gt_y,
        "scale"            : 10.0,
        "rotation"         : 0.0,
        "noise_level"      : noise_level,
        "ref_gamma"        : round(ref_gamma, 4),
        "search_gamma"     : round(search_gamma, 4)
    }

    return reference_img, search_img, gt_x, gt_y, metadata

def apply_sem_degradation(image, noise_level='medium', seed=None):
    """
    Applies realistic SEM-style degradation to an image.
    
    noise_level : 'low', 'medium', or 'high'
    Returns the degraded image (same shape, uint8)
    """
    rng = np.random.default_rng(seed)
    img = image.astype(np.float32)

    # --- Set degradation strength based on noise_level ---
    if noise_level == 'low':
        blur_sigma    = 0.5
        shot_scale    = 0.02
        gamma_range   = (0.9, 1.1)
    elif noise_level == 'medium':
        blur_sigma    = 1.2
        shot_scale    = 0.06
        gamma_range   = (0.75, 1.25)
    else:  # high
        blur_sigma    = 2.0
        shot_scale    = 0.12
        gamma_range   = (0.6, 1.4)

    # --- 1. Gaussian blur (simulates beam spot size / focus error) ---
    import cv2
    ksize = 0  # let OpenCV auto-calculate kernel size from sigma
    img = cv2.GaussianBlur(img, (ksize, ksize), sigmaX=blur_sigma)

    # --- 2. Shot noise (Poisson-like, simulates electron counting noise) ---
    # We scale the image, add gaussian noise proportional to signal,
    # then scale back — this approximates Poisson noise behaviour
    noise = rng.normal(0, shot_scale * 255, img.shape).astype(np.float32)
    img = img + noise

    # --- 3. Contrast/gamma change (simulates charging + detector variation) ---
    gamma = float(rng.uniform(gamma_range[0], gamma_range[1]))
    img = img / 255.0                          # normalise to 0-1
    img = np.power(np.clip(img, 0, 1), gamma)  # apply gamma
    img = img * 255.0                          # scale back

    # --- Clip to valid uint8 range and convert ---
    img = np.clip(img, 0, 255).astype(np.uint8)
    return img, gamma

if __name__ == "__main__":
    # Test generate_pair
    ref, search, gt_x, gt_y, meta = generate_pair(seed=42)

    print(f"Reference image shape: {ref.shape}")
    print(f"Search image shape:    {search.shape}")
    print(f"Ground truth (gt_x, gt_y): ({gt_x}, {gt_y})")
    print(f"Metadata: {meta}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].imshow(ref, cmap='gray', vmin=0, vmax=255)
    axes[0].set_title("Reference image (100x)\nzoomed-in close-up")

    axes[1].imshow(search, cmap='gray', vmin=0, vmax=255)
    axes[1].set_title(f"Search image (10x)\nTarget at ({gt_x}, {gt_y})")
    axes[1].plot(gt_x, gt_y, 'r+', markersize=20, markeredgewidth=2)

    plt.tight_layout()
    plt.show()