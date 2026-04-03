# dominant_attack_minimal.py
# Find dominant attack per group by lowest mean stability:
#   S(L) = cos(L, L*)  (paper Eq. 9)
# We approximate overall stability for an attack by averaging S(L)
# over all existing DCT coordinates (shared by all VBP blocks) and images.
#
# Assumptions (matches your project):
# - Run this file from inside the attacks/ folder.
# - Images are loaded as uint8, converted to float64 in [0,1].
# - DCT blocks come from dct_blocks.py (RGB -> YCbCr, DCT on Y only).

from pathlib import Path

import numpy as np
from PIL import Image

from attacks_they_discuss import (
    attack_none,
    attack_salt_pepper,
    attack_gaussian,
    attack_median_filter,
    attack_average_filter,
    attack_jpeg_compress,
    attack_hist_equalization,
    attack_luminance_change,
    attack_shielding,
    attack_scaling,
    attack_resizing,
    attack_arc,
    attack_histogram_plus_average,
    attack_resizing_plus_jpeg,
    attack_shielding_plus_scaling,
)

from dct_blocks import image_to_vbp_dct_blocks


# -----------------------------
# 1) Load source images (uint8)
# -----------------------------
IMAGE_PATHS = {
    "baboon":  Path("images") / "baboon.png",
    "lena":    Path("images") / "lena.png",
    "redhead": Path("images") / "redhead.png",
    "sunrise": Path("images") / "sunrise.png",
    "modern":  Path("images") / "modern.png",
    "Lake":    Path("images") / "Lake.png",
    "Sky":     Path("images") / "Sky.png",
}


def load_images_uint8(paths):
    images = {}
    for name, p in paths.items():
        if not p.exists():
            print(f"[WARN] Missing image: {p} (skipping)")
            continue
        images[name] = np.asarray(Image.open(p), dtype=np.uint8)
    return images


IMAGES_U8 = load_images_uint8(IMAGE_PATHS)


# ---------------------------------------
# 2) Attack groups (names + parameters)
# ---------------------------------------
ATTACK_GROUPS = {
    "G1": {
        "description": '16-attack "real scene" mix',
        "attacks": [
            {"name": "no_attack", "params": {}},
            {"name": "salt_pepper_noise", "params": {"density": 0.01}},
            {"name": "salt_pepper_noise", "params": {"density": 0.04}},
            {"name": "gaussian_noise", "params": {"mean": 0.0, "variance": 0.01}},
            {"name": "gaussian_noise", "params": {"mean": 0.0, "variance": 0.02}},
            {"name": "median_filter", "params": {"ksize": (3, 3)}},
            {"name": "average_filter", "params": {"ksize": (3, 3)}},
            {"name": "jpeg_compression", "params": {"quality": 50}},
            {"name": "jpeg_compression", "params": {"quality": 60}},
            {"name": "jpeg_compression", "params": {"quality": 70}},
            {"name": "jpeg_compression", "params": {"quality": 80}},
            {"name": "jpeg_compression", "params": {"quality": 90}},
            {"name": "histogram_equalization", "params": {}},
            {"name": "luminance_change", "params": {"factor": 0.5}},
            {"name": "luminance_change", "params": {"factor": 0.7}},
            {"name": "luminance_change", "params": {"factor": 1.2}},
            {"name": "luminance_change", "params": {"factor": 1.5}},
            {"name": "shielding", "params": {"ratio": 0.08}},
            {"name": "shielding", "params": {"ratio": 0.16}},
            {"name": "shielding", "params": {"ratio": 0.25}},
            {"name": "scaling", "params": {"factor": 0.6}},
            {"name": "scaling", "params": {"factor": 0.7}},
            {"name": "scaling", "params": {"factor": 1.2}},
            {"name": "scaling", "params": {"factor": 1.5}},
            {"name": "resizing", "params": {"factor": 0.5}},
            {"name": "resizing", "params": {"factor": 0.7}},
            {"name": "resizing", "params": {"factor": 1.2}},
            {"name": "resizing", "params": {"factor": 1.5}},
            {"name": "aspect_ratio_change", "params": {"scale_x": 1.5, "scale_y": 1.2}},
            {"name": "aspect_ratio_change", "params": {"scale_x": 0.8, "scale_y": 1.4}},
            {"name": "aspect_ratio_change", "params": {"scale_x": 1.4, "scale_y": 0.8}},
            {"name": "histogram_plus_average", "params": {"avg_ksize": (3, 3)}},
            {"name": "resizing_plus_jpeg", "params": {"resize_factor": 1.2, "jpeg_quality": 90}},
            {"name": "shielding_plus_scaling", "params": {"shield_ratio": 0.08, "scale_factor": 1.2}},
        ],
    },

    "G3": {
        "description": "online social network scene",
        "attacks": [
            {"name": "no_attack", "params": {}},
            {"name": "median_filter", "params": {"ksize": (3, 3)}},
            {"name": "average_filter", "params": {"ksize": (3, 3)}},
            {"name": "jpeg_compression", "params": {"quality": 70}},
            {"name": "jpeg_compression", "params": {"quality": 80}},
            {"name": "jpeg_compression", "params": {"quality": 90}},
        ],
    },

    "G4": {
        "description": "medical image scene",
        "attacks": [
            {"name": "no_attack", "params": {}},
            {"name": "salt_pepper_noise", "params": {"density": 0.01}},
            {"name": "luminance_change", "params": {"factor": 0.5}},
            {"name": "luminance_change", "params": {"factor": 0.7}},
            {"name": "luminance_change", "params": {"factor": 1.2}},
            {"name": "shielding", "params": {"ratio": 0.08}},
            {"name": "shielding", "params": {"ratio": 0.25}},
        ],
    },
}


# -----------------------------
# Helpers
# -----------------------------

def to_float64_01(img_u8):
    return img_u8.astype(np.float64) / 255.0


def attack_label(spec):
    name = spec["name"]
    params = spec.get("params", {}) or {}
    if not params:
        return name
    items = ", ".join(f"{k}={params[k]}" for k in sorted(params.keys()))
    return f"{name}({items})"


def apply_attack(img_f64, spec):
    name = spec["name"]
    p = spec.get("params", {}) or {}

    if name == "no_attack":
        return attack_none(img_f64)
    if name == "salt_pepper_noise":
        return attack_salt_pepper(img_f64, density=float(p["density"]))
    if name == "gaussian_noise":
        mean = float(p.get("mean", 0.0))
        var = float(p.get("variance", p.get("var", 0.01)))
        return attack_gaussian(img_f64, mean=mean, var=var)
    if name == "median_filter":
        k = p.get("ksize", 3)
        if isinstance(k, (tuple, list)):
            k = k[0]
        return attack_median_filter(img_f64, ksize=int(k))
    if name == "average_filter":
        k = p.get("ksize", 3)
        if isinstance(k, (tuple, list)):
            k = k[0]
        return attack_average_filter(img_f64, ksize=int(k))
    if name == "jpeg_compression":
        return attack_jpeg_compress(img_f64, quality=int(p["quality"]))
    if name == "histogram_equalization":
        return attack_hist_equalization(img_f64)
    if name == "luminance_change":
        return attack_luminance_change(img_f64, factor=float(p["factor"]))
    if name == "shielding":
        return attack_shielding(img_f64, proportion=float(p.get("ratio", p.get("proportion"))))
    if name == "scaling":
        return attack_scaling(img_f64, factor=float(p["factor"]))
    if name == "resizing":
        return attack_resizing(img_f64, factor=float(p["factor"]))
    if name == "aspect_ratio_change":
        fx = float(p.get("scale_x", p.get("fx")))
        fy = float(p.get("scale_y", p.get("fy")))
        return attack_arc(img_f64, fx=fx, fy=fy)
    if name == "histogram_plus_average":
        k = p.get("avg_ksize", 3)
        if isinstance(k, (tuple, list)):
            k = k[0]
        return attack_histogram_plus_average(img_f64, ksize=int(k))
    if name == "resizing_plus_jpeg":
        factor = float(p.get("resize_factor", p.get("factor", 1.2)))
        quality = int(p.get("jpeg_quality", p.get("quality", 90)))
        return attack_resizing_plus_jpeg(img_f64, factor=factor, quality=quality)
    if name == "shielding_plus_scaling":
        proportion = float(p.get("shield_ratio", p.get("proportion", 0.08)))
        factor = float(p.get("scale_factor", p.get("factor", 1.2)))
        return attack_shielding_plus_scaling(img_f64, proportion=proportion, factor=factor)

    raise KeyError(f"Unknown attack name: {name}")


def dct_tensor(img_f64, n_blocks=32):
    """Return A (v,h,w) where A[k,r,c] is DCT coeff at (r,c) from block k."""
    dct_blocks, _, _, _, _ = image_to_vbp_dct_blocks(img_f64, n=n_blocks)
    h = min(b.shape[0] for row in dct_blocks for b in row)
    w = min(b.shape[1] for row in dct_blocks for b in row)
    v = n_blocks * n_blocks
    A = np.empty((v, h, w), dtype=np.float64)

    k = 0
    for i in range(n_blocks):
        for j in range(n_blocks):
            A[k] = dct_blocks[i][j][:h, :w]
            k += 1
    return A, h, w


def mean_stability(A0, A1, h, w, reserved=((5, 5),), eps=1e-10):
    """Mean of S(L)=cos(L,L*) over all (r,c) in shared area, excluding reserved."""
    X = A0[:, :h, :w].reshape(A0.shape[0], h * w)
    Y = A1[:, :h, :w].reshape(A1.shape[0], h * w)

    dot = np.sum(X * Y, axis=0)
    nx = np.sqrt(np.sum(X * X, axis=0))
    ny = np.sqrt(np.sum(Y * Y, axis=0))
    denom = nx * ny

    cos = np.full_like(dot, np.nan, dtype=np.float64)
    m = denom > eps
    cos[m] = dot[m] / denom[m]

    include = np.ones((h, w), dtype=bool)
    for r, c in reserved:
        if 0 <= r < h and 0 <= c < w:
            include[r, c] = False

    cos = cos[include.reshape(-1)]
    return float(np.nanmean(cos))


def find_dominant_attack_per_group(images_u8, attack_groups, n_blocks=32):
    # Paper reserved (6,6) => Python (5,5)
    RESERVED = ((5, 5),)

    # Cache originals
    cache = {}
    for name, img_u8 in images_u8.items():
        img_f64 = to_float64_01(img_u8)
        A, h, w = dct_tensor(img_f64, n_blocks=n_blocks)
        cache[name] = (img_f64, A, h, w)

    for group_name, group in attack_groups.items():
        scores = []

        for spec in group["attacks"]:
            if spec["name"] == "no_attack":
                continue

            per_img = []
            for img_name, (orig_img, A0, h0, w0) in cache.items():
                att_img = apply_attack(orig_img, spec)
                A1, h1, w1 = dct_tensor(att_img, n_blocks=n_blocks)

                h = min(h0, h1)
                w = min(w0, w1)
                per_img.append(mean_stability(A0, A1, h, w, reserved=RESERVED))

            scores.append((attack_label(spec), float(np.mean(per_img))))

        scores.sort(key=lambda x: x[1])  # lowest mean stability
        dom_label, dom_score = scores[0]

        print(f"\n[{group_name}] {group.get('description','')}")
        print(f"Dominant attack (lowest mean stability): {dom_label}  | mean S = {dom_score:.6f}")
        for lab, sc in scores[:5]:
            print(f"  - {lab:45s} mean S = {sc:.6f}")


if __name__ == "__main__":
    find_dominant_attack_per_group(IMAGES_U8, ATTACK_GROUPS, n_blocks=32)
