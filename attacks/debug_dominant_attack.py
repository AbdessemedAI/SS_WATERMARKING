# debug_dct_compare_with_stability.py
# Compare numerically the DCT of the FIRST VBP block [0][0] (orig vs attacked)
# AND compute stability grid S(L)=cos(L,L*) for each (r,c) in a small window.
#
# Assumes your pipeline: uint8 -> float64 [0,1]
# Uses dct_blocks.py (RGB -> YCbCr, DCT on Y only) automatically.

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# --- imports (work whether you run from repo root or inside attacks/) ---
try:
    from attacks.dct_blocks import image_to_vbp_dct_blocks
    from attacks.attacks_they_discuss import (
        attack_salt_pepper,
        attack_gaussian,
        attack_average_filter,
        attack_median_filter,
        attack_jpeg_compress,
        attack_luminance_change,
        attack_shielding,
        attack_resizing,
        attack_scaling,
    )
except Exception:
    from dct_blocks import image_to_vbp_dct_blocks
    from attacks_they_discuss import (
        attack_salt_pepper,
        attack_gaussian,
        attack_average_filter,
        attack_median_filter,
        attack_jpeg_compress,
        attack_luminance_change,
        attack_shielding,
        attack_resizing,
        attack_scaling,
    )


def load_image_float01(path: str, force_rgb: bool = True) -> np.ndarray:
    """Load uint8 then convert to float64 [0,1]."""
    img = Image.open(path)
    img = img.convert("RGB") if force_rgb else img.convert("L")
    arr_u8 = np.array(img, dtype=np.uint8)
    return arr_u8.astype(np.float64) / 255.0


def annotate_matrix(M: np.ndarray, title: str, fmt: str = "{:.2f}", fontsize: int = 7):
    """Show a matrix with numbers drawn on top."""
    plt.figure()
    plt.imshow(M)
    plt.title(title)
    plt.axis("off")
    h, w = M.shape
    for i in range(h):
        for j in range(w):
            v = M[i, j]
            txt = "NaN" if np.isnan(v) else fmt.format(v)
            plt.text(j, i, txt, ha="center", va="center", fontsize=fontsize)


def compute_stability_grid(
    dct_blocks,
    dct_blocks_att,
    win: int,
    reserved_coords=((5, 5), (6, 6)),
    eps: float = 1e-10,
):
    """
    Compute S(L)=cos(L,L*) for each (r,c) inside a win×win window.

    L is the feature vector across all n*n blocks at coordinate (r,c).
    Only includes coords that exist in ALL blocks for BOTH original and attacked.
    Returns:
      S_grid: (h,w) with NaN where invalid/reserved
    """
    n = len(dct_blocks)
    if n != len(dct_blocks_att):
        raise ValueError("Original and attacked DCT grids must have same n.")

    # Find common max coordinate valid for ALL blocks in both images
    min_h = 10**9
    min_w = 10**9
    for i in range(n):
        for j in range(n):
            C0 = dct_blocks[i][j]
            C1 = dct_blocks_att[i][j]
            min_h = min(min_h, C0.shape[0], C1.shape[0])
            min_w = min(min_w, C0.shape[1], C1.shape[1])

    h = min(win, min_h)
    w = min(win, min_w)
    if h <= 0 or w <= 0:
        raise ValueError("No overlapping coordinate area between original and attacked blocks.")

    # Stack coefficients across blocks into tensors: (v, h, w)
    v = n * n
    X = np.zeros((v, h, w), dtype=np.float64)
    Y = np.zeros((v, h, w), dtype=np.float64)

    k = 0
    for i in range(n):
        for j in range(n):
            X[k] = dct_blocks[i][j][:h, :w]
            Y[k] = dct_blocks_att[i][j][:h, :w]
            k += 1

    # For each position (r,c), compute cosine between the two v-length vectors
    Xf = X.reshape(v, h * w)
    Yf = Y.reshape(v, h * w)

    dot = np.sum(Xf * Yf, axis=0)          # (h*w,)
    nx = np.sqrt(np.sum(Xf * Xf, axis=0))  # (h*w,)
    ny = np.sqrt(np.sum(Yf * Yf, axis=0))
    denom = nx * ny

    S_flat = np.full_like(dot, np.nan, dtype=np.float64)
    valid = denom > eps
    S_flat[valid] = dot[valid] / denom[valid]

    S_grid = S_flat.reshape(h, w)

    # Exclude reserved coords
    for r, c in reserved_coords:
        if 0 <= r < h and 0 <= c < w:
            S_grid[r, c] = np.nan

    return S_grid


def main():
    # -------------------------
    # CONFIG
    # -------------------------
    IMAGE_PATH = "images/baboon.png"  # <-- change this
    N_BLOCKS = 32                         # VBP grid (n x n)
    WIN = 8                               # top-left window size to display (e.g. 8 or 12)

    img = load_image_float01(IMAGE_PATH, force_rgb=True)

    # -------------------------
    # CHOOSE ONE ATTACK (edit only this section)
    # -------------------------
    img_att = attack_scaling(img, factor=0.7)
    # attack_salt_pepper(img, density=0.01)
    # attack_shielding(img, proportion=0.25)
    # attack_scaling(img, factor=0.7)
    # img_att = attack_luminance_change(img, factor=1.2)
    # img_att = attack_jpeg_compress(img, quality=70)
    # img_att = attack_resizing(img, scale=0.7)
    # -------------------------

    # DCT blocks (handled on Y for RGB inside dct_blocks.py)
    dct_blocks, _, _, _, _ = image_to_vbp_dct_blocks(img, n=N_BLOCKS)
    dct_blocks_att, _, _, _, _ = image_to_vbp_dct_blocks(img_att, n=N_BLOCKS)

    # --- Mean stability over ALL existing placements (full grid) ---
    S_all = compute_stability_grid(
    dct_blocks, dct_blocks_att,
    win=10**9,  # big number => function will clamp to full (min_h, min_w)
    reserved_coords=((5, 5), (5, 5))
    )
    mean_S_all = float(np.nanmean(S_all))
    count_valid = int(np.sum(~np.isnan(S_all)))
    print(f"\nMean stability over ALL valid coords (excluding reserved): {mean_S_all:.6f}  | count={count_valid}")

    # --- First block DCT compare ---
    C0 = dct_blocks[0][0]
    C1 = dct_blocks_att[0][0]
    win = min(WIN, C0.shape[0], C0.shape[1], C1.shape[0], C1.shape[1])
    C0w, C1w = C0[:win, :win], C1[:win, :win]
    Dw = C1w - C0w

    np.set_printoptions(precision=3, suppress=True)
    print(f"\nFirst block DCT window size: {win}x{win}")
    print("\nDCT (original) [0][0] top-left window:\n", C0w)
    print("\nDCT (attacked)  [0][0] top-left window:\n", C1w)
    print("\nDifference (attacked - original) window:\n", Dw)

    annotate_matrix(C0w, f"Original DCT block[0][0] (top-left {win}x{win})", fmt="{:.2f}", fontsize=8)
    annotate_matrix(C1w, f"Attacked DCT block[0][0] (top-left {win}x{win})", fmt="{:.2f}", fontsize=8)
    annotate_matrix(Dw,  f"Difference (att - orig) block[0][0] (top-left {win}x{win})", fmt="{:.2f}", fontsize=8)

    # --- Stability grid S(L)=cos(L,L*) across blocks ---
    S_grid = compute_stability_grid(dct_blocks, dct_blocks_att, win=WIN, reserved_coords=((5, 5), (5, 5)))
    annotate_matrix(S_grid, f"Stability grid S(L)=cos(L,L*) (top-left {S_grid.shape[0]}x{S_grid.shape[1]})",
                    fmt="{:.3f}", fontsize=8)

    # Optional: heatmap without numbers (fast visual)
    plt.figure()
    plt.imshow(S_grid, vmin=-1, vmax=1)
    plt.title("Stability heatmap (NaN=reserved/invalid)")
    plt.axis("off")

    plt.show()


if __name__ == "__main__":
    main()