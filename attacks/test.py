# main.py  (PIL version) - test ALL attacks

import os
import numpy as np
from PIL import Image

from attacks_they_discuss import (
    # Batch #1
    attack_none,
    attack_salt_pepper,
    attack_gaussian,
    attack_median_filter,
    attack_average_filter,

    # Single attacks (batch #2)
    attack_jpeg_compress,
    attack_hist_equalization,
    attack_luminance_change,
    attack_shielding,
    attack_scaling,
    attack_resizing,

    # ARC + combined attacks (batch #3)
    attack_arc,
    attack_histogram_plus_average,
    attack_resizing_plus_jpeg,
    attack_shielding_plus_scaling,

    # G5 extras (batch #4)
    attack_gaussian_varset,
    attack_scaling_plus_average,
    attack_jpeg_plus_scaling,
)


def load_png_uint8(path: str) -> np.ndarray:
    img = Image.open(path).convert("RGB")  # keep consistent 3-channel
    return np.array(img, dtype=np.uint8)


def save_png_uint8(path: str, img_u8: np.ndarray) -> None:
    Image.fromarray(img_u8).save(path)


def to_float64_01(img_u8: np.ndarray) -> np.ndarray:
    return img_u8.astype(np.float64) / 255.0


def to_uint8(img_f64: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(img_f64 * 255.0), 0, 255).astype(np.uint8)


def main():
    img_path = os.path.join("images", "baboon.png")
    out_dir = "outputs"
    os.makedirs(out_dir, exist_ok=True)

    img_u8 = load_png_uint8(img_path)
    print("Loaded image:", img_u8.shape, img_u8.dtype)

    img = to_float64_01(img_u8)

    # Reproducible noise
    rng = np.random.default_rng(123)

    # List of (name, function_call_as_lambda)
    tests = []

    # ---- Batch #1 ----
    tests += [
        ("none", lambda: attack_none(img)),
        ("sp_0p01", lambda: attack_salt_pepper(img, density=0.01, rng=rng)),
        ("sp_0p04", lambda: attack_salt_pepper(img, density=0.04, rng=rng)),
        ("gauss_var0p01", lambda: attack_gaussian(img, mean=0.0, var=0.01, rng=rng)),
        ("gauss_var0p02", lambda: attack_gaussian(img, mean=0.0, var=0.02, rng=rng)),
        ("median_3x3", lambda: attack_median_filter(img, ksize=3)),
        ("avg_3x3", lambda: attack_average_filter(img, ksize=3)),
    ]

    # ---- JPEG 50..90 ----
    for q in [50, 60, 70, 80, 90]:
        tests.append((f"jpeg_q{q}", lambda q=q: attack_jpeg_compress(img, quality=q)))

    # ---- Histogram equalization ----
    tests.append(("hist_eq", lambda: attack_hist_equalization(img)))

    # ---- Luminance change ----
    for f in [0.5, 0.7, 1.2, 1.5]:
        tag = str(f).replace(".", "p")
        tests.append((f"lum_{tag}", lambda f=f: attack_luminance_change(img, factor=f)))

    # ---- Shielding ----
    for p in [0.08, 0.16, 0.25]:
        tag = str(p).replace(".", "p")
        tests.append((f"shield_{tag}", lambda p=p: attack_shielding(img, proportion=p)))

    # ---- Scaling (PAPER: output size changes) ----
    for f in [0.5, 0.7, 1.2, 1.5]:
        tag = str(f).replace(".", "p")
        tests.append((f"scaling_{tag}", lambda f=f: attack_scaling(img, factor=f)))

    # ---- Resizing (resize then restore) ----
    for f in [0.5, 0.7, 1.2, 1.5]:
        tag = str(f).replace(".", "p")
        tests.append((f"resizing_{tag}", lambda f=f: attack_resizing(img, factor=f)))

    # ---- ARC (fx x fy) ----
    arc_params = [(1.5, 1.2), (0.8, 1.4), (1.4, 0.8)]
    for fx, fy in arc_params:
        tagx = str(fx).replace(".", "p")
        tagy = str(fy).replace(".", "p")
        tests.append((f"arc_{tagx}x{tagy}", lambda fx=fx, fy=fy: attack_arc(img, fx=fx, fy=fy)))

    # ---- Combined attacks ----
    tests += [
        ("H_A_hist_plus_avg_3x3", lambda: attack_histogram_plus_average(img, ksize=3)),
        ("R_J_resizing1p2_jpeg90", lambda: attack_resizing_plus_jpeg(img, factor=1.2, quality=90)),
        ("S_S_shield0p08_scale1p2", lambda: attack_shielding_plus_scaling(img, proportion=0.08, factor=1.2)),
    ]

    # ---- G5 extras ----
    for v in [0.0001, 0.001, 0.01]:
        tag = str(v).replace(".", "p")
        tests.append((f"gauss_var{tag}", lambda v=v: attack_gaussian_varset(img, var=v, mean=0.0, rng=rng)))

    tests += [
        ("scale0p75_avg3x3", lambda: attack_scaling_plus_average(img, factor=0.75, ksize=3)),
        ("jpeg70_scale0p75", lambda: attack_jpeg_plus_scaling(img, quality=70, factor=0.75)),
    ]

    # ---- Run & save ----
    ok, fail = 0, 0
    for name, fn in tests:
        try:
            out = fn()

            if out.dtype != np.float64:
                raise TypeError(f"{name}: expected float64 output, got {out.dtype}")

            # Shape rule:
            # - Most attacks keep the original size
            # - PAPER "scaling" changes size, so allow it for scaling-containing tags
            allows_shape_change = (
                name.startswith("scaling_")
                or name.startswith("jpeg70_scale")        # your tag
                or name.startswith("scale0p75_")          # your tag
                or name.startswith("S_S_")                # shielding+scaling tag
            )

            if not allows_shape_change and out.shape != img.shape:
                raise ValueError(f"{name}: shape changed from {img.shape} to {out.shape}")

            # For attacks that allow shape change, still validate it's a valid image
            if allows_shape_change:
                if out.ndim != img.ndim:
                    raise ValueError(f"{name}: ndim changed from {img.ndim} to {out.ndim}")
                if out.ndim == 3 and out.shape[2] != img.shape[2]:
                    raise ValueError(f"{name}: channels changed from {img.shape[2]} to {out.shape[2]}")
                if out.shape[0] < 2 or out.shape[1] < 2:
                    raise ValueError(f"{name}: output too small: {out.shape}")

            out_u8 = to_uint8(out)
            out_path = os.path.join(out_dir, f"baboon_{name}.png")
            save_png_uint8(out_path, out_u8)

            print(f"[OK]  {name:28s} -> {out_path}")
            ok += 1
        except Exception as e:
            print(f"[FAIL] {name:28s} -> {type(e).__name__}: {e}")
            fail += 1

    print(f"\nDone. OK={ok}, FAIL={fail}. Check outputs/.")


if __name__ == "__main__":
    main()