"""
Attacks implemented (all follow ONE convention):

Convention
----------
- Input  : numpy.ndarray float64 in [0, 1]
          shape = (H, W) for grayscale OR (H, W, 3) for RGB
- Output : numpy.ndarray float64 in [0, 1] with the SAME shape as input
- Notes  :
    * All functions clip results to [0, 1].
    * Noise variances are defined in the normalized [0,1] intensity domain.
    * Geometric operations use PIL resizing (bilinear by default).
    * “Scaling” keeps the output size the same by padding/cropping after resize.
    * “Resizing” means resize by factor then restore back to original size.

Attacks (paper parameter values)
--------------------------------
Basic / single attacks
- No Attack:
    * Returns a copy of the image.

- Salt & Pepper Noise:
    * density = 0.01, 0.04
    * Randomly corrupts 'density' fraction of pixels:
        - half set to 0 (pepper), half set to 1 (salt).

- Gaussian Noise:
    * mean = 0
    * variance = 0.01, 0.02   (G1/G2 settings)
    * variance = 0.0001, 0.001, 0.01   (G5 settings)
    * Adds N(mean, variance) noise in [0,1] domain.

- Median Filtering:
    * window = 3x3
    * SciPy-based median filter, applied per-channel.

- Average Filtering:
    * window = 3x3
    * SciPy-based mean filter (uniform filter), applied per-channel.

- JPEG Compression:
    * quality = 50, 60, 70, 80, 90
    * Converts to uint8 -> JPEG encode/decode -> back to float64.

- Histogram Equalization:
    * Grayscale: equalize directly.
    * RGB: equalize luminance (Y) in YCbCr space and convert back to RGB.

- Luminance Change:
    * factor = 0.5, 0.7, 1.2, 1.5
    * Simple brightness scaling: out = clip(img * factor).

- Shielding:
    * proportion = 0.08, 0.16, 0.25
    * Replaces the TOP-LEFT region with zeros.
      The region is chosen so its area ≈ proportion of the image area.

- Scaling:
    * factor = 0.5, 0.7, 1.2, 1.5
    * Resize by factor, then:
        - factor < 1: pad to original size (centered)
        - factor > 1: crop center to original size
      (output size stays equal to input size)

- Resizing:
    * factor = 0.5, 0.7, 1.2, 1.5
    * Resize by factor, then resize back to original size.

- Aspect Ratio Change (ARC):
    * (fx, fy) = (1.5, 1.2), (0.8, 1.4), (1.4, 0.8)
    * Disproportionate resize (width*fx, height*fy), then restore original size.

Combined attacks (paper examples)
---------------------------------
- Histogram + Average (H&A):
    * Histogram equalization followed by average filtering (3x3).

- Resizing + JPEG (R&J):
    * Resizing factor 1.2 followed by JPEG quality 90.

- Shielding + Scaling (S&S):
    * Shielding proportion 0.08 followed by Scaling factor 1.2.

- Scaling + Average:
    * Scaling factor 0.75 followed by average filtering (3x3).   (G5)

- JPEG + Scaling:
    * JPEG quality 70 followed by Scaling factor 0.75.           (G5)
"""

from __future__ import annotations
from typing import Optional
import numpy as np
from io import BytesIO
from PIL import Image

Array = np.ndarray


def attack_none(img: Array) -> Array:
    """No Attack."""
    if img.dtype != np.float64:
        raise TypeError(f"attack_none expects float64, got {img.dtype}")
    return img.copy()


def attack_salt_pepper(img: Array, density: float, rng: Optional[np.random.Generator] = None) -> Array:
    """
    Salt & Pepper noise.
    density: fraction of pixels corrupted (e.g., 0.01 or 0.04).
    Half pepper (0), half salt (1). Applies per-pixel across all channels.
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_salt_pepper expects float64, got {img.dtype}")
    if density < 0.0 or density > 1.0:
        raise ValueError("density must be in [0, 1].")

    if rng is None:
        rng = np.random.default_rng()

    out = img.copy()
    h, w = out.shape[:2]
    n = int(round(density * h * w))
    if n <= 0:
        return np.clip(out, 0.0, 1.0)

    idx = rng.choice(h * w, size=n, replace=False)
    ys = idx // w
    xs = idx % w

    half = n // 2
    pepper = np.arange(n)[:half]
    salt = np.arange(n)[half:]

    if out.ndim == 2:
        out[ys[pepper], xs[pepper]] = 0.0
        out[ys[salt], xs[salt]] = 1.0
    else:
        out[ys[pepper], xs[pepper], :] = 0.0
        out[ys[salt], xs[salt], :] = 1.0

    return np.clip(out, 0.0, 1.0)


def attack_gaussian(img: Array, mean: float = 0.0, var: float = 0.01,
                    rng: Optional[np.random.Generator] = None) -> Array:
    """
    Gaussian noise N(mean, var) added in [0,1] space.
    Paper uses mean=0 and var in {0.01, 0.02}.
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_gaussian expects float64, got {img.dtype}")
    if var < 0.0:
        raise ValueError("var must be >= 0.")

    if rng is None:
        rng = np.random.default_rng()

    sigma = float(np.sqrt(var))
    noise = rng.normal(loc=float(mean), scale=sigma, size=img.shape).astype(np.float64)

    out = img + noise
    return np.clip(out, 0.0, 1.0)


def attack_median_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Median filter (3x3 in paper).
    Input: float64 image in [0,1]
    Output: float64 image in [0,1]
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_median_filter expects float64, got {img.dtype}")
    if ksize <= 0 or (ksize % 2) == 0:
        raise ValueError("ksize must be a positive odd integer (e.g., 3).")

    # Import here so we don't silently swallow import errors
    from scipy.ndimage import median_filter

    out = img.copy()
    if out.ndim == 2:
        out = median_filter(out, size=ksize, mode="nearest")
    else:
        for c in range(out.shape[2]):
            out[..., c] = median_filter(out[..., c], size=ksize, mode="nearest")

    return np.clip(out, 0.0, 1.0)


def attack_average_filter(img: np.ndarray, ksize: int = 3) -> np.ndarray:
    """
    Average filter (3x3 in paper).
    Input: float64 image in [0,1]
    Output: float64 image in [0,1]
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_average_filter expects float64, got {img.dtype}")
    if ksize <= 0 or (ksize % 2) == 0:
        raise ValueError("ksize must be a positive odd integer (e.g., 3).")

    from scipy.ndimage import uniform_filter

    out = img.copy()
    if out.ndim == 2:
        out = uniform_filter(out, size=ksize, mode="nearest")
    else:
        for c in range(out.shape[2]):
            out[..., c] = uniform_filter(out[..., c], size=ksize, mode="nearest")

    return np.clip(out, 0.0, 1.0)


def attack_jpeg_compress(img: Array, quality: int) -> Array:
    """
    JPEG compression attack.
    quality: 50, 60, 70, 80, 90 (paper values)
    Input:  float64 image in [0,1] (HxW or HxWx3)
    Output: float64 image in [0,1]
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_jpeg_compress expects float64, got {img.dtype}")
    if quality < 1 or quality > 100:
        raise ValueError("quality must be in [1,100].")

    x = np.clip(img, 0.0, 1.0)
    u8 = np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)

    if u8.ndim == 2:
        pil = Image.fromarray(u8, mode="L")
    else:
        if u8.shape[2] != 3:
            raise ValueError("JPEG function supports HxW or HxWx3 only.")
        pil = Image.fromarray(u8, mode="RGB")

    buf = BytesIO()
    # subsampling=0 keeps higher chroma fidelity (more stable for experiments)
    pil.save(buf, format="JPEG", quality=int(quality), subsampling=0, optimize=True)
    buf.seek(0)

    pil2 = Image.open(buf)
    pil2.load()

    if u8.ndim == 2:
        rec = np.array(pil2.convert("L"), dtype=np.uint8)
        out = rec.astype(np.float64) / 255.0
    else:
        rec = np.array(pil2.convert("RGB"), dtype=np.uint8)
        out = rec.astype(np.float64) / 255.0

    return np.clip(out, 0.0, 1.0)


def attack_hist_equalization(img: Array) -> Array:
    """
    Histogram equalization attack.
    - Grayscale: equalize directly
    - Color (HxWx3): equalize luminance (Y) in YCbCr, then convert back to RGB
    Input/Output: float64 in [0,1]
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_hist_equalization expects float64, got {img.dtype}")

    x = np.clip(img, 0.0, 1.0)
    u8 = np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)

    def _eq_u8_channel(ch_u8: np.ndarray) -> np.ndarray:
        # Standard histogram equalization (uint8)
        hist = np.bincount(ch_u8.ravel(), minlength=256).astype(np.int64)
        cdf = hist.cumsum()
        # avoid division by zero
        nz = np.nonzero(cdf)[0]
        if nz.size == 0:
            return ch_u8.copy()
        cdf_min = cdf[nz[0]]
        denom = (cdf[-1] - cdf_min)
        if denom <= 0:
            return ch_u8.copy()
        lut = np.floor((cdf - cdf_min) * 255.0 / denom + 0.5).clip(0, 255).astype(np.uint8)
        return lut[ch_u8]

    if u8.ndim == 2:
        eq = _eq_u8_channel(u8)
        return eq.astype(np.float64) / 255.0

    if u8.ndim == 3 and u8.shape[2] == 3:
        pil = Image.fromarray(u8, mode="RGB").convert("YCbCr")
        ycbcr = np.array(pil, dtype=np.uint8)
        y = ycbcr[..., 0]
        y_eq = _eq_u8_channel(y)
        ycbcr_eq = ycbcr.copy()
        ycbcr_eq[..., 0] = y_eq
        pil_eq = Image.fromarray(ycbcr_eq, mode="YCbCr").convert("RGB")
        eq_rgb = np.array(pil_eq, dtype=np.uint8)
        return eq_rgb.astype(np.float64) / 255.0

    raise ValueError("attack_hist_equalization supports HxW or HxWx3 only.")


def attack_luminance_change(img: Array, factor: float) -> Array:
    """
    Luminance/brightness change: multiply by factor then clip.
    factor: 0.5, 0.7, 1.2, 1.5 (paper values)
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_luminance_change expects float64, got {img.dtype}")
    out = np.clip(img * float(factor), 0.0, 1.0)
    return out


def attack_shielding(img: Array, proportion: float) -> Array:
    """
    Shielding attack: replace the TOP-LEFT region with zeros.
    proportion: 0.08, 0.16, 0.25 (paper values)
    Implementation: make a top-left rectangle whose area is approx proportion of total
    by using side ratios sqrt(proportion) for both height and width.
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_shielding expects float64, got {img.dtype}")
    if proportion < 0.0 or proportion > 1.0:
        raise ValueError("proportion must be in [0,1].")

    out = img.copy()
    h, w = out.shape[:2]
    r = float(np.sqrt(proportion))
    hh = int(round(h * r))
    ww = int(round(w * r))
    hh = max(0, min(h, hh))
    ww = max(0, min(w, ww))

    if out.ndim == 2:
        out[:hh, :ww] = 0.0
    else:
        out[:hh, :ww, :] = 0.0

    return np.clip(out, 0.0, 1.0)


def attack_scaling(img: Array, factor: float, interp: int = Image.BILINEAR) -> Array:
    """
    Scaling attack (PAPER DEFINITION):
    - Resize by factor
    - Output size CHANGES to (round(H*factor), round(W*factor))

    Paper Table 1: "Scaling: scaling the height and width proportionally
    according to a factor: 0.5–1.5"
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_scaling expects float64, got {img.dtype}")
    if factor <= 0:
        raise ValueError("factor must be > 0.")

    x = np.clip(img, 0.0, 1.0)
    u8 = np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)

    h, w = u8.shape[:2]
    new_h = max(1, int(round(h * float(factor))))
    new_w = max(1, int(round(w * float(factor))))

    mode = "L" if u8.ndim == 2 else "RGB"
    pil = Image.fromarray(u8 if mode == "L" else u8[:, :, :3], mode=mode)
    scaled = pil.resize((new_w, new_h), resample=interp)

    out_u8 = np.array(scaled, dtype=np.uint8)
    out = out_u8.astype(np.float64) / 255.0
    return np.clip(out, 0.0, 1.0)


def attack_resizing(img: Array, factor: float, interp: int = Image.BILINEAR) -> Array:
    """
    Resizing attack (PAPER DEFINITION):
    - Resize by factor (size changes)
    - Then restore back to original size

    Paper Table 1: "Resizing: scaling factor, then restoring the scaled image
    to its original size"
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_resizing expects float64, got {img.dtype}")
    if factor <= 0:
        raise ValueError("factor must be > 0.")

    x = np.clip(img, 0.0, 1.0)
    u8 = np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)

    h, w = u8.shape[:2]
    new_h = max(1, int(round(h * float(factor))))
    new_w = max(1, int(round(w * float(factor))))

    mode = "L" if u8.ndim == 2 else "RGB"
    pil = Image.fromarray(u8 if mode == "L" else u8[:, :, :3], mode=mode)

    tmp = pil.resize((new_w, new_h), resample=interp)     # scale
    restored = tmp.resize((w, h), resample=interp)        # restore

    out_u8 = np.array(restored, dtype=np.uint8)
    out = out_u8.astype(np.float64) / 255.0
    return np.clip(out, 0.0, 1.0)

def attack_arc(img: Array, fx: float, fy: float, interp: int = Image.BILINEAR) -> Array:
    """
    Aspect Ratio Change (ARC): disproportionate scaling, then restore to original size.
    Paper examples: (fx,fy) in {(1.5,1.2), (0.8,1.4), (1.4,0.8)}

    Input/Output: float64 in [0,1]
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_arc expects float64, got {img.dtype}")
    if fx <= 0 or fy <= 0:
        raise ValueError("fx and fy must be > 0.")

    x = np.clip(img, 0.0, 1.0)
    u8 = np.clip(np.rint(x * 255.0), 0, 255).astype(np.uint8)

    h, w = u8.shape[:2]
    new_w = max(1, int(round(w * float(fx))))
    new_h = max(1, int(round(h * float(fy))))

    mode = "L" if u8.ndim == 2 else "RGB"
    pil = Image.fromarray(u8 if mode == "L" else u8[:, :, :3], mode=mode)

    warped = pil.resize((new_w, new_h), resample=interp)
    restored = warped.resize((w, h), resample=interp)

    out_u8 = np.array(restored, dtype=np.uint8)
    out = out_u8.astype(np.float64) / 255.0
    return np.clip(out, 0.0, 1.0)


def attack_histogram_plus_average(img: Array, ksize: int = 3) -> Array:
    """
    Combined attack H&A: Histogram Equalization + Average Filtering.
    Paper example: H&A (- / 3x3)

    Requires that you already defined:
      - attack_hist_equalization(img)
      - attack_average_filter(img, ksize)
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_histogram_plus_average expects float64, got {img.dtype}")

    # Call your existing standalone functions (must exist in same file)
    out = attack_hist_equalization(img)
    out = attack_average_filter(out, ksize=ksize)
    return np.clip(out, 0.0, 1.0)


def attack_resizing_plus_jpeg(img: Array, factor: float = 1.2, quality: int = 90) -> Array:
    """
    Combined attack R&J: Resizing + JPEG.
    Paper example: R&J (1.2 / 90%)

    Requires that you already defined:
      - attack_resizing(img, factor)
      - attack_jpeg_compress(img, quality)
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_resizing_plus_jpeg expects float64, got {img.dtype}")

    out = attack_resizing(img, factor=factor)
    out = attack_jpeg_compress(out, quality=quality)
    return np.clip(out, 0.0, 1.0)


def attack_shielding_plus_scaling(img: Array, proportion: float = 0.08, factor: float = 1.2) -> Array:
    """
    Combined attack S&S: Shielding + Scaling.
    Paper example: S&S (8% / 1.2)

    Requires that you already defined:
      - attack_shielding(img, proportion)
      - attack_scaling(img, factor)
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_shielding_plus_scaling expects float64, got {img.dtype}")

    out = attack_shielding(img, proportion=proportion)
    out = attack_scaling(out, factor=factor)
    return np.clip(out, 0.0, 1.0)


def attack_gaussian_varset(img: Array, var: float, mean: float = 0.0,
                           rng: np.random.Generator | None = None) -> Array:
    """
    Gaussian noise for the G5 setting (paper): var in {0.0001, 0.001, 0.01}, mean=0.
    NOTE: variance is in normalized [0,1] intensity domain.
    Input/Output: float64 in [0,1]
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_gaussian_varset expects float64, got {img.dtype}")
    if var < 0.0:
        raise ValueError("var must be >= 0.")

    if rng is None:
        rng = np.random.default_rng()

    sigma = float(np.sqrt(var))
    noise = rng.normal(loc=float(mean), scale=sigma, size=img.shape).astype(np.float64)
    out = img + noise
    return np.clip(out, 0.0, 1.0)


def attack_scaling_plus_average(img: Array, factor: float = 0.75, ksize: int = 3) -> Array:
    """
    Combined attack (G5): Scaling + Average filtering.
    Paper example: 0.75 / 3x3

    Requires that you already defined:
      - attack_scaling(img, factor)
      - attack_average_filter(img, ksize)
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_scaling_plus_average expects float64, got {img.dtype}")

    out = attack_scaling(img, factor=factor)
    out = attack_average_filter(out, ksize=ksize)
    return np.clip(out, 0.0, 1.0)


def attack_jpeg_plus_scaling(img: Array, quality: int = 70, factor: float = 0.75) -> Array:
    """
    Combined attack (G5): JPEG + Scaling.
    Paper example: 70% / 0.75

    Requires that you already defined:
      - attack_jpeg_compress(img, quality)
      - attack_scaling(img, factor)
    """
    if img.dtype != np.float64:
        raise TypeError(f"attack_jpeg_plus_scaling expects float64, got {img.dtype}")

    out = attack_jpeg_compress(img, quality=quality)
    out = attack_scaling(out, factor=factor)
    return np.clip(out, 0.0, 1.0)