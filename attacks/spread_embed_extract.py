# file: spread_embed_extract.py
#
# Spread-spectrum watermarking in VBP-DCT domain (additive embedding).
# Assumes images are float64 in [0,1] (NO x255 scaling).
# Python indexing ONLY: all DCT coords are 0-based.

import numpy as np

# Import DCT/VBP/YCbCr helpers from dct_blocks.py
# Works whether you run from project root or from inside attacks/
try:
    from attacks.dct_blocks import image_to_vbp_dct_blocks, reconstruct_from_vbp_dct_blocks
except Exception:
    from dct_blocks import image_to_vbp_dct_blocks, reconstruct_from_vbp_dct_blocks


# ----------------------------
# Helpers
# ----------------------------
def _normalize_img(img: np.ndarray) -> np.ndarray:
    """
    Accept (H,W), (H,W,1), (H,W,3).
    Enforce float64 and clip to [0,1].
    """
    if not isinstance(img, np.ndarray):
        raise TypeError("img must be a numpy array.")
    if img.dtype != np.float64:
        raise TypeError(f"Expected img float64 in [0,1], got {img.dtype}.")
    if img.ndim == 3 and img.shape[2] == 1:
        img = img[..., 0]
    if img.ndim not in (2, 3):
        raise ValueError("Expected grayscale (H,W)/(H,W,1) or RGB (H,W,3).")
    if img.ndim == 3 and img.shape[2] != 3:
        raise ValueError("Color images must be RGB with shape (H,W,3).")
    return np.clip(img, 0.0, 1.0)


def _check_coord_in_block(C: np.ndarray, coord: tuple[int, int], i: int, j: int):
    r, c = coord
    if r < 0 or c < 0 or r >= C.shape[0] or c >= C.shape[1]:
        raise ValueError(
            f"coord {coord} out of bounds for block ({i},{j}) with DCT shape {C.shape}. "
            f"Choose a smaller (row,col)."
        )


# ----------------------------
# Spread watermark math
# ----------------------------
def compute_spread_watermark(bits_pm1: np.ndarray, D: np.ndarray) -> np.ndarray:
    """
    Input:
      bits_pm1: (u,) in {-1,+1}
      D:        (u,v) codebook
    Output:
      W_spread: (v,) where W_spread = bits_pm1 @ D
    """
    bits_pm1 = np.asarray(bits_pm1, dtype=np.float64).reshape(-1)
    if D.ndim != 2:
        raise ValueError("D must be 2D (u,v).")
    u, _ = D.shape
    if bits_pm1.shape[0] != u:
        raise ValueError(f"bits length {bits_pm1.shape[0]} != D rows u={u}")
    return bits_pm1 @ D


# ----------------------------
# Feature vector (L) at (r,c) (0-based)
# ----------------------------
def feature_vector_from_image(
    img: np.ndarray,
    coord: tuple[int, int],
    n: int = 32,
) -> np.ndarray:
    """
    Builds L (length v=n*n) by taking the same DCT coefficient (r,c)
    from each of the n*n VBP blocks.

    Input:
      img: float64 in [0,1], grayscale or RGB
      coord: (r,c) 0-based DCT coordinate
    Return:
      L: (v,) where v=n*n
    """
    img = _normalize_img(img)

    dct_blocks, _, _, _, _ = image_to_vbp_dct_blocks(img, n=n)

    v = n * n
    L = np.zeros(v, dtype=np.float64)

    k = 0
    for i in range(n):
        for j in range(n):
            C = dct_blocks[i][j]
            _check_coord_in_block(C, coord, i, j)
            r, c = coord
            L[k] = C[r, c]
            k += 1

    return L


# ----------------------------
# Embedding (additive) (0-based coord)
# ----------------------------
def embed_spread_watermark(
    img: np.ndarray,
    W_spread: np.ndarray,
    alpha: float,
    coord: tuple[int, int],
    n: int = 32,
) -> np.ndarray:
    """
    Additive embedding: C[r,c] += alpha * W_spread[k]

    Input:
      img: float64 in [0,1], grayscale or RGB
      W_spread: (v,) where v=n*n
      alpha: embedding strength (tuned for [0,1] scale)
      coord: (r,c) 0-based DCT coordinate
    Return:
      watermarked image, same type as input (gray->gray, RGB->RGB)
    """
    img = _normalize_img(img)

    W_spread = np.asarray(W_spread, dtype=np.float64).reshape(-1)
    v = n * n
    if W_spread.shape[0] != v:
        raise ValueError(f"W_spread length {W_spread.shape[0]} != v={v} (n*n).")

    dct_blocks, sizes_h, sizes_w, cb, cr = image_to_vbp_dct_blocks(img, n=n)

    k = 0
    for i in range(n):
        for j in range(n):
            C = dct_blocks[i][j]
            _check_coord_in_block(C, coord, i, j)
            r, c = coord
            C[r, c] = C[r, c] + alpha * W_spread[k]
            k += 1

    return reconstruct_from_vbp_dct_blocks(dct_blocks, sizes_h, sizes_w, cb=cb, cr=cr)


# ----------------------------
# Extraction (correlation signs) (0-based coord)
# ----------------------------
def extract_bits(
    img_attacked: np.ndarray,
    D: np.ndarray,
    coord: tuple[int, int],
    n: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Input:
      img_attacked: float64 in [0,1], grayscale or RGB
      D: (u,v) codebook used at embedding
      coord: (r,c) 0-based embedding DCT coordinate
    Return:
      bits_hat: (u,) in {-1,+1}
      corr: (u,) correlation values
    """
    if D.ndim != 2:
        raise ValueError("D must be 2D (u,v).")
    u, v = D.shape
    if v != n * n:
        raise ValueError(f"D has v={v} but expected n*n={n*n}.")

    L = feature_vector_from_image(img_attacked, coord=coord, n=n)  # (v,)
    corr = D @ L  # (u,)
    bits_hat = np.where(corr >= 0.0, 1.0, -1.0).astype(np.float64)
    return bits_hat, corr


# ----------------------------
# Location identifier decoding (48 bits)
# ----------------------------
def decode_location_identifier(bits48_pm1: np.ndarray) -> tuple[int, int]:
    """
    Input: 48 bits in {-1,+1} = 3 copies of 16 bits
    Output: (s,t) as integers (0..99)
    """
    b = np.asarray(bits48_pm1, dtype=np.float64).reshape(-1)
    if b.shape[0] != 48:
        raise ValueError(f"Expected 48 bits, got {b.shape[0]}.")

    bits01 = (b > 0).astype(np.int8)          # +1->1, -1->0
    copies = bits01.reshape(3, 16)            # (3,16)
    voted = (np.sum(copies, axis=0) >= 2).astype(np.int8)

    digits = []
    for k in range(4):
        nibble = voted[k * 4:(k + 1) * 4]
        val = int(nibble[0] * 8 + nibble[1] * 4 + nibble[2] * 2 + nibble[3])
        if val > 9:
            raise ValueError(f"Invalid decoded digit {val} from nibble {nibble.tolist()}.")
        digits.append(val)

    s = digits[0] * 10 + digits[1]
    t = digits[2] * 10 + digits[3]
    return s, t


# ----------------------------
# Convenience: embed location-id + main watermark
# ----------------------------
def embed_two_watermarks(
    img: np.ndarray,
    wm_bits_pm1: np.ndarray,
    D_wm: np.ndarray,
    alpha_wm: float,
    coord_wm: tuple[int, int],
    loc_bits48_pm1: np.ndarray,
    D_loc: np.ndarray,
    alpha_loc: float,
    coord_loc: tuple[int, int] = (5, 5),  # paper (6,6) -> python (5,5)
    n: int = 32,
) -> np.ndarray:
    """
    Embed:
      1) location identifier (48 bits) at coord_loc (default (5,5) == paper (6,6))
      2) main watermark bits at coord_wm
    """
    img = _normalize_img(img)

    Wloc_spread = compute_spread_watermark(loc_bits48_pm1, D_loc)
    Wwm_spread = compute_spread_watermark(wm_bits_pm1, D_wm)

    out = embed_spread_watermark(img=img, W_spread=Wloc_spread, alpha=alpha_loc, coord=coord_loc, n=n)
    out = embed_spread_watermark(img=out, W_spread=Wwm_spread, alpha=alpha_wm, coord=coord_wm, n=n)
    return out