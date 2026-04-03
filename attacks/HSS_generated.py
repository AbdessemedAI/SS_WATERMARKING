# HSS.py
# HSS (Hybrid Strategy Selection) - select an attack-aware embedding location (s,t)
# based on the paper's 3 goals:
#   Goal 1: High stability  S(L) = cos(L, L*)
#   Goal 2: Small modulus   ||L||
#   Goal 3: Small weight    alpha0' (Eq. 20) / alpha0 (Eq. 21)
#
# IMPORTANT CONVENTIONS IN THIS PROJECT
# ------------------------------------
# - Images are float64 in [0,1] (you load uint8, then convert).
# - Coordinates (row,col) are PYTHON 0-based.
# - Paper reserved location (6,6) becomes (5,5) in python.
#
# This module assumes it is run/imported from inside the ./attacks folder.

from __future__ import annotations

import numpy as np

from dct_blocks import image_to_vbp_dct_blocks
from ss_watermark import generate_codebooks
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
    attack_scaling_plus_average,
    attack_jpeg_plus_scaling,
)


# -----------------------------
# Small helpers (use existing project functions; don't re-implement VBP/DCT)
# -----------------------------
def to_float64_01(img_u8: np.ndarray) -> np.ndarray:
    """uint8 -> float64 in [0,1]"""
    return img_u8.astype(np.float64) / 255.0


def _dct_min_hw(dct_blocks: list[list[np.ndarray]]) -> tuple[int, int]:
    """Smallest (h,w) among all DCT blocks => coordinates valid in *every* block."""
    min_h = 10**9
    min_w = 10**9
    n = len(dct_blocks)
    for i in range(n):
        for j in range(n):
            h, w = dct_blocks[i][j].shape[:2]
            if h < min_h:
                min_h = h
            if w < min_w:
                min_w = w
    return int(min_h), int(min_w)


def _coeff_tensor(dct_blocks: list[list[np.ndarray]], h: int, w: int) -> np.ndarray:
    """
    Convert nested DCT blocks to a tensor A of shape (v,h,w), where v=n*n.
    A[k, r, c] is the DCT coefficient at (r,c) of block k.
    """
    n = len(dct_blocks)
    v = n * n
    A = np.empty((v, h, w), dtype=np.float64)
    k = 0
    for i in range(n):
        for j in range(n):
            A[k] = dct_blocks[i][j][:h, :w]
            k += 1
    return A


def _attack_label(spec: dict) -> str:
    """Human-readable label for printing."""
    name = spec.get("name", "attack")
    params = spec.get("params", {}) or {}
    if not params:
        return name
    items = ", ".join(f"{k}={params[k]}" for k in sorted(params.keys()))
    return f"{name}({items})"


def apply_attack(img_f64: np.ndarray, spec_or_fn, image_name: str = "") -> np.ndarray:
    """
    Apply a dominant attack either by:
      - passing a spec dict: {"name": "...", "params": {...}}
      - OR passing a callable: fn(img_f64) -> attacked_img_f64
    """
    if callable(spec_or_fn):
        out = spec_or_fn(img_f64)
        return np.clip(out.astype(np.float64), 0.0, 1.0)

    spec = spec_or_fn
    name = spec["name"]
    p = spec.get("params", {}) or {}

    if name == "no_attack":
        return attack_none(img_f64)

    if name == "salt_pepper_noise":
        return attack_salt_pepper(img_f64, density=float(p.get("density", 0.01)))

    if name == "gaussian_noise":
        return attack_gaussian(img_f64, mean=float(p.get("mean", 0.0)), variance=float(p.get("variance", 0.01)))

    if name == "median_filter":
        return attack_median_filter(img_f64, ksize=tuple(p.get("ksize", (3, 3))))

    if name == "average_filter":
        return attack_average_filter(img_f64, ksize=tuple(p.get("ksize", (3, 3))))

    if name == "jpeg_compression":
        return attack_jpeg_compress(img_f64, quality=int(p.get("quality", 70)))

    if name == "histogram_equalization":
        return attack_hist_equalization(img_f64)

    if name == "luminance_change":
        return attack_luminance_change(img_f64, factor=float(p.get("factor", 1.2)))

    if name == "shielding":
        return attack_shielding(img_f64, ratio=float(p.get("ratio", 0.08)))

    if name == "scaling":
        return attack_scaling(img_f64, factor=float(p.get("factor", 0.7)))

    if name == "resizing":
        return attack_resizing(img_f64, factor=float(p.get("factor", 0.7)))

    if name == "aspect_ratio_change":
        return attack_arc(img_f64, scale_x=float(p.get("scale_x", 1.2)), scale_y=float(p.get("scale_y", 1.2)))

    # combined
    if name == "histogram_plus_average":
        return attack_histogram_plus_average(img_f64, avg_ksize=tuple(p.get("avg_ksize", (3, 3))))

    if name == "resizing_plus_jpeg":
        return attack_resizing_plus_jpeg(img_f64, resize_factor=float(p.get("resize_factor", 1.2)),
                                         jpeg_quality=int(p.get("jpeg_quality", 80)))

    if name == "shielding_plus_scaling":
        return attack_shielding_plus_scaling(img_f64, shield_ratio=float(p.get("shield_ratio", 0.08)),
                                             scale_factor=float(p.get("scale_factor", 1.2)))

    if name == "scaling_plus_average":
        return attack_scaling_plus_average(img_f64, scale_factor=float(p.get("scale_factor", 0.7)),
                                           avg_ksize=tuple(p.get("avg_ksize", (3, 3))))

    if name == "jpeg_plus_scaling":
        return attack_jpeg_plus_scaling(img_f64, jpeg_quality=int(p.get("jpeg_quality", 70)),
                                        scale_factor=float(p.get("scale_factor", 0.7)))

    raise ValueError(f"Unknown attack name: {name}")


# -----------------------------
# Core math: stability, modulus, alpha0'
# -----------------------------
def _cosine_cols(X: np.ndarray, Y: np.ndarray, eps: float = 1e-10) -> np.ndarray:
    """
    X,Y: (v,m) => cosine per column (m,)
    Returns NaN for columns with tiny norm.
    """
    dot = np.sum(X * Y, axis=0)
    nx = np.sqrt(np.sum(X * X, axis=0))
    ny = np.sqrt(np.sum(Y * Y, axis=0))
    denom = nx * ny
    out = np.full_like(dot, np.nan, dtype=np.float64)
    m = denom > eps
    out[m] = dot[m] / denom[m]
    return out


def _alpha0prime_per_position(T: np.ndarray, wm_bits_pm1: np.ndarray | None, eps: float = 1e-12) -> np.ndarray:
    """
    Compute alpha0' (Eq. 20) *per position* given:
      T = D @ L*   shape (u, m)

    If wm_bits_pm1 is provided (shape (u,), values +-1):
      alpha0'[pos] = max_i abs(T[i,pos]) over i where wm_bits[i] * T[i,pos] < 0
      (only bits that would be wrong without sufficient alpha).
    If wm_bits_pm1 is None:
      we use worst-case (approx): alpha0'[pos] = max_i abs(T[i,pos])

    Returns: alpha0' shape (m,)
    """
    absT = np.abs(T)

    if wm_bits_pm1 is None:
        return np.max(absT, axis=0)

    w = wm_bits_pm1.reshape(-1, 1)
    mismatch = (w * T) < 0.0
    masked = np.where(mismatch, absT, -np.inf)
    a = np.max(masked, axis=0)
    # if no mismatch for a position => alpha0' = 0
    a[~np.isfinite(a)] = 0.0
    # avoid negative zero etc
    a = np.maximum(a, 0.0)
    return a + 0.0 * eps


# -----------------------------
# HSS main function
# -----------------------------
def hss_select_location(
    images_u8: dict[str, np.ndarray],
    dominant_attack,                       # spec dict or callable
    *,
    n_blocks: int = 32,
    reserved: tuple[int, int] = (5, 5),    # paper (6,6) -> python (5,5)
    stability_threshold: float = 0.2,      # LS-I threshold
    k1: int = 30,                           # keep top k1 by smallest ||L||
    k2: int = 10,                           # verify top k2 by re-checking stability
    u_bits: int = 128,                      # watermark payload u
    D: np.ndarray | None = None,            # (u,v). If None, generate with seed.
    seed: int = 42,
    wm_bits_pm1: np.ndarray | None = None,  # (u,) in {-1,+1} for Eq20 condition; optional
    eps: float = 1e-10,
    verbose: bool = True,
) -> tuple[tuple[int, int], dict]:
    """
    Implements HSS Algorithm 1 (paper Sec. 3.2):

      Step 1 (Goal 1 & 2):
        - Compute stability S(L)=cos(L, L*) for each candidate (r,c)
        - Keep coords with S >= threshold  -> LS-I
        - Sort LS-I by small modulus ||L||, keep top k1 -> LS-II

      Step 2 (Goal 3):
        - Score LS-II by 1/alpha0' (Eq. 20) (or worst-case if wm_bits_pm1 is None)

      Step 3:
        - Take top k2 by score, re-check stability and pick the best final coord.

    Candidate coords are limited to those that exist in ALL DCT blocks for BOTH
    original and attacked images (important for scaling/resizing + VBP).

    Returns:
      (best_r, best_c), info_dict
    """
    if not images_u8:
        raise ValueError("images_u8 is empty.")

    # Ensure / build D (u,v)
    v = n_blocks * n_blocks
    if D is None:
        D_wm, _, _ = generate_codebooks(v=v, u_wm=u_bits, u_loc=48, seed=seed)
        D = D_wm
    D = np.asarray(D, dtype=np.float64)
    if D.shape[1] != v:
        raise ValueError(f"D has v={D.shape[1]} columns, expected {v} (=n_blocks*n_blocks).")
    if D.shape[0] != u_bits:
        raise ValueError(f"D has u={D.shape[0]} rows, expected u_bits={u_bits}.")

        # --------------------------------------------------------------
    # Watermark bits for Eq. (20):
    # If not provided, generate a random ±1 watermark (length u_bits).
    # This matches paper: wi ∈ {-1, +1}. :contentReference[oaicite:1]{index=1}
    # --------------------------------------------------------------
    wm_bits_source = "provided"
    if wm_bits_pm1 is None:
        rng = np.random.default_rng(seed + 999)  # separate stream from codebook seed
        wm_bits_pm1 = rng.choice(np.array([-1.0, 1.0], dtype=np.float64), size=u_bits)
        wm_bits_source = "generated"
    else:
        wm_bits_pm1 = np.asarray(wm_bits_pm1, dtype=np.float64).reshape(-1)
        if wm_bits_pm1.shape[0] != u_bits:
            raise ValueError(f"wm_bits_pm1 length {wm_bits_pm1.shape[0]} != u_bits={u_bits}.")
        # force to -1/+1
        wm_bits_pm1 = np.where(wm_bits_pm1 >= 0, 1.0, -1.0)

    # ------------------------------------------------------------------
    # Precompute tensors per image: A_orig, A_att (cropped later to global H,W)
    # ------------------------------------------------------------------
    per_img = {}
    H_global = 10**9
    W_global = 10**9

    for name, img_u8 in images_u8.items():
        img_f64 = to_float64_01(img_u8)

        dct_orig, _, _, _, _ = image_to_vbp_dct_blocks(img_f64, n=n_blocks)
        oh, ow = _dct_min_hw(dct_orig)
        A_orig = _coeff_tensor(dct_orig, oh, ow)

        img_att = apply_attack(img_f64, dominant_attack, image_name=name)
        dct_att, _, _, _, _ = image_to_vbp_dct_blocks(img_att, n=n_blocks)
        ah, aw = _dct_min_hw(dct_att)
        A_att = _coeff_tensor(dct_att, ah, aw)

        h = min(oh, ah)
        w = min(ow, aw)
        H_global = min(H_global, h)
        W_global = min(W_global, w)

        per_img[name] = {
            "A_orig": A_orig[:, :h, :w],
            "A_att": A_att[:, :h, :w],
        }

    H_global = int(H_global)
    W_global = int(W_global)
    if H_global <= 0 or W_global <= 0:
        raise ValueError("No overlapping DCT coordinate area between original and attacked across images.")

    m = H_global * W_global  # number of candidate positions before excluding reserved/invalid
    if verbose:
        lab = _attack_label(dominant_attack) if isinstance(dominant_attack, dict) else getattr(dominant_attack, "__name__", "callable_attack")
        print(f"[HSS] Dominant attack = {lab}")
        print(f"[HSS] Common valid coordinate window across images = (H,W)=({H_global},{W_global})  => m={m}")

    # ------------------------------------------------------------------
    # Step 1: Stability S(L)=cos(L,L*) and modulus ||L||
    # ------------------------------------------------------------------
    S_list = []
    norm_list = []

    for name, d in per_img.items():
        A0 = d["A_orig"][:, :H_global, :W_global].reshape(v, m)   # (v,m)
        A1 = d["A_att"][:, :H_global, :W_global].reshape(v, m)    # (v,m)

        S = _cosine_cols(A0, A1, eps=eps)                         # (m,), NaN if tiny norm
        nx = np.sqrt(np.sum(A0 * A0, axis=0))                     # (m,)

        S_list.append(S)
        norm_list.append(nx)

        # store reshaped matrices for later use
        d["Lmat"] = A0
        d["Lstar_mat"] = A1

    S_stack = np.stack(S_list, axis=0)        # (n_img, m)
    norm_stack = np.stack(norm_list, axis=0)  # (n_img, m)

    S_mean = np.nanmean(S_stack, axis=0)      # (m,)
    norm_mean = np.mean(norm_stack, axis=0)   # (m,)

    # candidate mask: valid stability and not reserved
    include = np.ones((H_global, W_global), dtype=bool)
    rr, cc = reserved
    if 0 <= rr < H_global and 0 <= cc < W_global:
        include[rr, cc] = False

    mask_valid = include.reshape(-1) & np.isfinite(S_mean)
    mask_ls1 = mask_valid & (S_mean >= float(stability_threshold))

    ls1_idx = np.where(mask_ls1)[0]
    if ls1_idx.size == 0:
        raise RuntimeError(
            f"No locations passed stability_threshold={stability_threshold}. "
            f"Try lowering the threshold or check attack parameters."
        )

    # LS-II: among LS-I, keep k1 smallest ||L||
    ls1_norms = norm_mean[ls1_idx]
    order = np.argsort(ls1_norms)  # ascending
    k1_eff = min(int(k1), order.size)
    ls2_idx = ls1_idx[order[:k1_eff]]

    if verbose:
        print(f"[HSS] LS-I size = {ls1_idx.size} (S >= {stability_threshold})")
        print(f"[HSS] LS-II size = {ls2_idx.size} (top k1={k1_eff} smallest ||L||)")

    # ------------------------------------------------------------------
    # Step 2: Score LS-II by 1/alpha0' (Eq. 20)
    # ------------------------------------------------------------------
    # compute alpha0' per image, then aggregate across images (mean)
    alpha_per_img = []

    for name, d in per_img.items():
        Lstar_sel = d["Lstar_mat"][:, ls2_idx]        # (v,k1)
        Tstar = D @ Lstar_sel                          # (u,k1)  == [|L|cosθi + |K|cosβi] across i
        alpha = _alpha0prime_per_position(Tstar, wm_bits_pm1)  # (k1,)
        alpha_per_img.append(alpha)

    alpha_stack = np.stack(alpha_per_img, axis=0)      # (n_img, k1)
    alpha_agg = np.mean(alpha_stack, axis=0)           # (k1,)

    scores = 1.0 / (alpha_agg + 1e-12)                 # higher is better
    score_order = np.argsort(-scores)                  # descending
    k2_eff = min(int(k2), score_order.size)
    topk2_local = score_order[:k2_eff]
    topk2_idx = ls2_idx[topk2_local]

    if verbose:
        print(f"[HSS] Step 2: choose top k2={k2_eff} by score=1/alpha0'")
        best_i = topk2_local[0]
        print(f"      best score = {scores[best_i]:.6g}, alpha0'={alpha_agg[best_i]:.6g}, "
              f"S_mean={S_mean[ls2_idx[best_i]]:.6f}, ||L||={norm_mean[ls2_idx[best_i]]:.6g}")

    # ------------------------------------------------------------------
    # Step 3: Re-check stability among top k2 and choose best (highest stability)
    # ------------------------------------------------------------------
    final_stab = np.zeros(k2_eff, dtype=np.float64)

    for t, flat_idx in enumerate(topk2_idx):
        r = int(flat_idx // W_global)
        c = int(flat_idx % W_global)

        per = []
        for name, d in per_img.items():
            L = d["Lmat"][:, flat_idx]
            Ls = d["Lstar_mat"][:, flat_idx]
            denom = float(np.linalg.norm(L) * np.linalg.norm(Ls))
            if denom <= eps:
                continue
            per.append(float(np.dot(L, Ls) / denom))
        final_stab[t] = float(np.mean(per)) if per else -1.0

    best_t = int(np.argmax(final_stab))
    best_flat = int(topk2_idx[best_t])
    best_r = int(best_flat // W_global)
    best_c = int(best_flat % W_global)

    info = {
        "H": H_global,
        "W": W_global,
        "LS1_size": int(ls1_idx.size),
        "LS2_size": int(ls2_idx.size),
        "k2_size": int(k2_eff),
        "best_flat": best_flat,
        "best_r": best_r,
        "best_c": best_c,
        "best_stability": float(final_stab[best_t]),
        "best_score": float(scores[topk2_local[best_t]]),
        "best_alpha0p": float(alpha_agg[topk2_local[best_t]]),
        "reserved": reserved,
        "stability_threshold": float(stability_threshold),
        "dominant_attack": _attack_label(dominant_attack) if isinstance(dominant_attack, dict) else "callable",
        "wm_bits_source": wm_bits_source,
        "wm_bits_pm1": wm_bits_pm1.copy(),
    }

    if verbose:
        print(f"[HSS] Selected location (r,c) = ({best_r},{best_c})  "
              f"stability={info['best_stability']:.6f}  alpha0'={info['best_alpha0p']:.6g}")

    return (best_r, best_c), info




# -----------------------------
# Example usage (edit dominant attack manually)
# -----------------------------
if __name__ == "__main__":
    # Example: load ONE image as uint8 (replace with your loader)
    # Here we just show how to call hss_select_location when you already have images_u8.
    print("Run HSS by importing this module and calling hss_select_location(...).")
