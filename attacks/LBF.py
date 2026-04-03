# file: attacks/lbf_refine_pipeline.py

from __future__ import annotations

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


# --- robust imports (works when running from project root or from inside attacks/) ---
try:
    from attacks.ss_watermark import generate_codebooks, encode_location_identifier
    from attacks.HSS_generated import hss_select_location, apply_attack, to_float64_01
    from attacks.spread_embed_extract import (
        compute_spread_watermark,
        embed_spread_watermark,
        extract_bits,
        decode_location_identifier,
        feature_vector_from_image,
    )
except Exception:
    from ss_watermark import generate_codebooks, encode_location_identifier
    from HSS_generated import hss_select_location, apply_attack, to_float64_01
    from spread_embed_extract import (
        compute_spread_watermark,
        embed_spread_watermark,
        extract_bits,
        decode_location_identifier,
        feature_vector_from_image,
    )


def random_bits_pm1(u: int, seed: int = 123) -> np.ndarray:
    """Random watermark bits in {-1,+1}, shape (u,)."""
    rng = np.random.default_rng(seed)
    return rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=int(u))


def ber(bits_hat_pm1: np.ndarray, bits_true_pm1: np.ndarray) -> float:
    """Bit error rate for {-1,+1} vectors."""
    b1 = np.asarray(bits_hat_pm1, dtype=np.float64).reshape(-1)
    b2 = np.asarray(bits_true_pm1, dtype=np.float64).reshape(-1)
    if b1.shape != b2.shape:
        raise ValueError(f"BER shape mismatch: {b1.shape} vs {b2.shape}")
    return float(np.mean((b1 * b2) < 0.0))


def theoretical_alpha0p(
    img_f64: np.ndarray,
    dominant_attack,
    coord: tuple[int, int],
    bits_pm1: np.ndarray,
    D: np.ndarray,
    n_blocks: int = 32,
    tiny_alpha: float = 0.0,
) -> float:
    """
    Compute theoretical alpha0' (Eq.20) at a coordinate using dot-products:
      T = D @ L*  (L* is attacked feature vector)
      alpha0' = max |T_i| over i where bits[i]*T_i < 0
    """
    L = feature_vector_from_image(img_f64, coord=coord, n=n_blocks)
    img_star = apply_attack(img_f64, dominant_attack)
    L_star = feature_vector_from_image(img_star, coord=coord, n=n_blocks)

    T = D @ L_star  # (u,)
    mask = (bits_pm1 * T) < 0.0
    if np.any(mask):
        return float(np.max(np.abs(T[mask])))
    return float(tiny_alpha)


def find_min_alpha_threshold(
    eval_ber_fn,
    alpha_init: float,
    *,
    alpha_floor: float = 1e-6,
    grow_factor: float = 1.5,
    max_grow_iters: int = 25,
    bisect_iters: int = 25,
    verbose: bool = True,
    label: str = "",
) -> float:
    """
    Paper “threshold” logic:
      - Start from alpha_init.
      - If BER>0 => increase alpha until BER==0.
      - Then search down (binary search) to find smallest alpha that still yields BER==0.

    Returns: alpha_best (>= alpha_floor)
    """
    alpha_init = float(alpha_init)
    alpha = max(alpha_init, alpha_floor)

    b = eval_ber_fn(alpha)
    if verbose:
        print(f"[{label}] start alpha={alpha:.6g} -> BER={b:.6g}")

    # 1) Grow until BER==0
    it = 0
    while b > 0.0 and it < max_grow_iters:
        alpha *= grow_factor
        b = eval_ber_fn(alpha)
        it += 1
        if verbose:
            print(f"[{label}] grow -> alpha={alpha:.6g}  BER={b:.6g}")

    if b > 0.0:
        raise RuntimeError(f"[{label}] Could not reach BER=0 after growing alpha. Last alpha={alpha}, BER={b}")

    alpha_high = alpha  # success

    # 2) Find a failing low bound (optional but helps binary search)
    alpha_low = alpha_floor
    b_low = eval_ber_fn(alpha_low)
    if verbose:
        print(f"[{label}] floor alpha={alpha_low:.6g} -> BER={b_low:.6g}")

    # If even alpha_floor succeeds, we still return alpha_floor as minimal allowed.
    if b_low == 0.0:
        if verbose:
            print(f"[{label}] BER=0 already at alpha_floor; returning alpha_floor={alpha_floor:.6g}")
        return float(alpha_floor)

    # Now: alpha_low fails, alpha_high succeeds -> binary search
    low = alpha_low
    high = alpha_high
    for k in range(bisect_iters):
        mid = 0.5 * (low + high)
        bmid = eval_ber_fn(mid)
        if verbose:
            print(f"[{label}] bisect {k+1:02d}: mid={mid:.6g}  BER={bmid:.6g}")
        if bmid == 0.0:
            high = mid
        else:
            low = mid

    return float(high)


def plot_original_and_watermarked(img: np.ndarray, wm: np.ndarray, title_suffix: str = ""):
    """Plot original vs watermarked (no attack)."""
    plt.figure()
    if img.ndim == 2:
        plt.imshow(img, cmap="gray", vmin=0, vmax=1)
    else:
        plt.imshow(img, vmin=0, vmax=1)
    plt.title(f"Original {title_suffix}".strip())
    plt.axis("off")

    plt.figure()
    if wm.ndim == 2:
        plt.imshow(wm, cmap="gray", vmin=0, vmax=1)
    else:
        plt.imshow(wm, vmin=0, vmax=1)
    plt.title(f"Watermarked (no attack) {title_suffix}".strip())
    plt.axis("off")
    plt.show()


def run_pipeline(
    image_path: str = "images/sunrise.png",
    dominant_attack: dict | callable = None,
    *,
    n_blocks: int = 32,
    seed_codebooks: int = 42,
    seed_watermark: int = 123,
    verbose: bool = True,
):
    """
    Full LBF pipeline you requested.
    """
    if dominant_attack is None:
        dominant_attack = {"name": "scaling", "params": {"factor": 0.7}}

    # 1) Load image as uint8 and float64 [0,1]
    img_u8 = np.array(Image.open(image_path), dtype=np.uint8)
    img_f64 = to_float64_01(img_u8)

    # 2) Generate codebooks
    v = n_blocks * n_blocks
    D_wm, D_loc, _ = generate_codebooks(v=v, u_wm=128, u_loc=48, seed=seed_codebooks)

    # 3) Generate random 128-bit watermark bits
    wm_bits = random_bits_pm1(128, seed=seed_watermark)

    # 4) Run HSS to select best coord (and get theoretical alpha0' for watermark)
    images_u8 = {"img": img_u8}
    best_rc, info = hss_select_location(
        images_u8,
        dominant_attack=dominant_attack,
        n_blocks=n_blocks,
        u_bits=128,
        D=D_wm,
        wm_bits_pm1=wm_bits,
        verbose=verbose,
    )
    alpha0p_wm_theory = float(info["best_alpha0p"])

    if verbose:
        print(f"\n[PIPE] HSS best_rc={best_rc}, theoretical alpha0'(wm)={alpha0p_wm_theory:.6g}")

    # 5) Encode chosen location into 48-bit identifier (±1)
    loc_bits48 = encode_location_identifier(best_rc[0], best_rc[1])

    # 6) Compute theoretical alpha0' for location-id at fixed coord (5,5) == paper (6,6)
    coord_loc = (5, 5)
    alpha0p_loc_theory = theoretical_alpha0p(
        img_f64=img_f64,
        dominant_attack=dominant_attack,
        coord=coord_loc,
        bits_pm1=loc_bits48,
        D=D_loc,
        n_blocks=n_blocks,
        tiny_alpha=0.0,
    )
    if verbose:
        print(f"[PIPE] theoretical alpha0'(loc@{coord_loc})={alpha0p_loc_theory:.6g}")

    # Precompute spread vectors
    Wloc_spread = compute_spread_watermark(loc_bits48, D_loc)
    Wwm_spread = compute_spread_watermark(wm_bits, D_wm)

    # 7) Refine alpha for LOCATION identifier (embed only location-id -> attack -> extract -> BER)
    def eval_loc(alpha: float) -> float:
        wm_img = embed_spread_watermark(img_f64, Wloc_spread, alpha, coord_loc, n=n_blocks)
        att = apply_attack(wm_img, dominant_attack)
        bits_hat, _ = extract_bits(att, D_loc, coord_loc, n=n_blocks)
        return ber(bits_hat, loc_bits48)

    alpha_loc_best = find_min_alpha_threshold(
        eval_loc,
        alpha_init=alpha0p_loc_theory,
        alpha_floor=1e-6,
        verbose=verbose,
        label=f"LOC@{coord_loc}",
    )

    # 8) Refine alpha for MAIN watermark (embed location-id with fixed alpha_loc_best, then embed main -> attack -> extract main -> BER)
    def eval_wm(alpha: float) -> float:
        tmp = embed_spread_watermark(img_f64, Wloc_spread, alpha_loc_best, coord_loc, n=n_blocks)
        wm_img = embed_spread_watermark(tmp, Wwm_spread, alpha, best_rc, n=n_blocks)
        att = apply_attack(wm_img, dominant_attack)
        bits_hat, _ = extract_bits(att, D_wm, best_rc, n=n_blocks)
        return ber(bits_hat, wm_bits)

    # (Optional) you can also compute a per-image theoretical alpha0' here, but we keep HSS alpha as requested.
    alpha_wm_best = find_min_alpha_threshold(
        eval_wm,
        alpha_init=alpha0p_wm_theory,
        alpha_floor=1e-6,
        verbose=verbose,
        label=f"WM@{best_rc}",
    )

    print("\n========== FINAL ALPHAS ==========")
    print(f"alpha_loc_best (for coord (6,6) paper -> (5,5) python): {alpha_loc_best:.6g}")
    print(f"alpha_wm_best  (for best_rc={best_rc}): {alpha_wm_best:.6g}")
    print("=================================\n")

    # 9) Embed both watermarks (NO attack) and plot original vs watermarked
    wm_img_clean = embed_spread_watermark(img_f64, Wloc_spread, alpha_loc_best, coord_loc, n=n_blocks)
    wm_img_clean = embed_spread_watermark(wm_img_clean, Wwm_spread, alpha_wm_best, best_rc, n=n_blocks)

    plot_original_and_watermarked(img_f64, wm_img_clean, title_suffix=f"(best_rc={best_rc})")

    # 10) Apply dominant attack again, extract location-id, decode rc, extract watermark, count correct bits
    attacked = apply_attack(wm_img_clean, dominant_attack)

    loc_hat, _ = extract_bits(attacked, D_loc, coord_loc, n=n_blocks)
    dec_r, dec_c = decode_location_identifier(loc_hat)

    wm_hat, _ = extract_bits(attacked, D_wm, (dec_r, dec_c), n=n_blocks)
    num_true = int(np.sum((wm_hat * wm_bits) > 0.0))

    print("[RESULT] decoded location from identifier:", (dec_r, dec_c))
    print("[RESULT] expected best_rc:", best_rc)
    print("[RESULT] correct watermark bits:", num_true, "/ 128")

    return {
        "best_rc": best_rc,
        "decoded_rc": (dec_r, dec_c),
        "alpha_loc_best": alpha_loc_best,
        "alpha_wm_best": alpha_wm_best,
        "wm_bits": wm_bits,
        "loc_bits48": loc_bits48,
        "watermarked_clean": wm_img_clean,
        "attacked": attacked,
        "num_true_bits": num_true,
    }


if __name__ == "__main__":
    dominant = {"name": "scaling", "params": {"factor": 0.6}}
    run_pipeline(image_path="images/sunrise.png", dominant_attack=dominant, verbose=True)