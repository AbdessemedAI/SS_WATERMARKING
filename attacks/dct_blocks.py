# file: dct_blocks.py
# Image -> VBP (n×n) -> 2D DCT per block
# Supports:
#   - Grayscale: DCT on image
#   - RGB: RGB -> YCbCr, DCT only on Y, keep Cb/Cr unchanged
#
# Also provides inverse:
#   - IDCT per block + VBP merge
#   - If Cb/Cr provided: YCbCr -> RGB

import numpy as np
from scipy.fft import dct, idct

from vbp import vbp_partition, vbp_merge


# ----------------------------
# DCT / IDCT helpers
# ----------------------------
def dct2(block: np.ndarray) -> np.ndarray:
    """2D DCT-II with orthonormal normalization."""
    return dct(dct(block, axis=0, norm="ortho"), axis=1, norm="ortho")


def idct2(coeffs: np.ndarray) -> np.ndarray:
    """2D inverse DCT (IDCT) with orthonormal normalization."""
    return idct(idct(coeffs, axis=0, norm="ortho"), axis=1, norm="ortho")


# ----------------------------
# RGB <-> YCbCr (float64 in [0,1])
# Full-range JPEG-style YCbCr with 0.5 chroma offset
# ----------------------------
def rgb_to_ycbcr(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    rgb: float64 in [0,1], shape (H,W,3)
    returns (Y, Cb, Cr) each float64, shape (H,W)
    """
    if rgb.dtype != np.float64:
        raise TypeError(f"Expected rgb dtype float64, got {rgb.dtype}.")
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected RGB image shape (H,W,3).")

    x = np.clip(rgb, 0.0, 1.0)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]

    # ITU-R BT.601 luma/chroma (full-range with 0.5 offsets for Cb/Cr)
    y  = 0.299000 * r + 0.587000 * g + 0.114000 * b
    cb = -0.168736 * r - 0.331264 * g + 0.500000 * b + 0.5
    cr = 0.500000 * r - 0.418688 * g - 0.081312 * b + 0.5

    return np.clip(y, 0.0, 1.0), np.clip(cb, 0.0, 1.0), np.clip(cr, 0.0, 1.0)


def ycbcr_to_rgb(y: np.ndarray, cb: np.ndarray, cr: np.ndarray) -> np.ndarray:
    """
    y,cb,cr: float64 in [0,1], each shape (H,W)
    returns rgb float64 in [0,1], shape (H,W,3)
    """
    if y.dtype != np.float64 or cb.dtype != np.float64 or cr.dtype != np.float64:
        raise TypeError("Expected y/cb/cr dtype float64.")
    if y.shape != cb.shape or y.shape != cr.shape:
        raise ValueError("y, cb, cr must have the same shape.")

    y  = np.clip(y, 0.0, 1.0)
    cb = np.clip(cb, 0.0, 1.0) - 0.5
    cr = np.clip(cr, 0.0, 1.0) - 0.5

    r = y + 1.402000 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772000 * cb

    rgb = np.stack([r, g, b], axis=-1)
    return np.clip(rgb, 0.0, 1.0)


# ----------------------------
# Forward: image -> VBP DCT blocks
# ----------------------------
def image_to_vbp_dct_blocks(img: np.ndarray, n: int = 32):
    """
    If grayscale (H,W):
        returns (dct_blocks, sizes_h, sizes_w, None, None)

    If RGB (H,W,3):
        converts RGB->YCbCr, applies VBP+DCT on Y only
        returns (y_dct_blocks, sizes_h, sizes_w, Cb, Cr)

    All inputs expected float64 in [0,1].
    """
    if img.dtype != np.float64:
        raise TypeError(f"Expected img dtype float64, got {img.dtype}.")

    # Grayscale
    if img.ndim == 2:
        blocks, sizes_h, sizes_w = vbp_partition(np.clip(img, 0.0, 1.0), n=n)
        dct_blocks = [[dct2(blocks[i][j]) for j in range(n)] for i in range(n)]
        return dct_blocks, sizes_h, sizes_w, None, None

    # RGB -> YCbCr, DCT only on Y
    if img.ndim == 3 and img.shape[2] == 3:
        y, cb, cr = rgb_to_ycbcr(img)
        blocks, sizes_h, sizes_w = vbp_partition(y, n=n)
        y_dct_blocks = [[dct2(blocks[i][j]) for j in range(n)] for i in range(n)]
        return y_dct_blocks, sizes_h, sizes_w, cb, cr

    raise ValueError("Expected grayscale (H,W) or RGB (H,W,3).")


# ----------------------------
# Inverse: VBP DCT blocks -> image
# ----------------------------
def reconstruct_from_vbp_dct_blocks(
    dct_blocks,
    sizes_h: np.ndarray,
    sizes_w: np.ndarray,
    cb: np.ndarray | None = None,
    cr: np.ndarray | None = None,
) -> np.ndarray:
    """
    If cb/cr are None:
        IDCT blocks + VBP merge -> grayscale (H,W)

    If cb/cr provided:
        IDCT blocks -> Y, then YCbCr -> RGB (H,W,3)
    """
    n = len(dct_blocks)

    # IDCT each block
    spatial_blocks = [[idct2(dct_blocks[i][j]) for j in range(n)] for i in range(n)]
    y_or_gray = vbp_merge(spatial_blocks, sizes_h, sizes_w)
    y_or_gray = np.clip(y_or_gray.astype(np.float64), 0.0, 1.0)

    if cb is None and cr is None:
        return y_or_gray  # grayscale

    if cb is None or cr is None:
        raise ValueError("Provide both cb and cr, or neither.")

    return ycbcr_to_rgb(y_or_gray, cb, cr)