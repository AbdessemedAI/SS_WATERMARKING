import numpy as np

# ============================================================
# 1) Orthonormal spreading codes (Hadamard-based)
#    D_i = H_i / sqrt(v)  ->  D @ D.T = I
# ============================================================

def hadamard(n: int) -> np.ndarray:
    """Hadamard matrix H (n must be power of 2). Entries ±1, and H @ H.T = n I."""
    if n < 1 or (n & (n - 1)) != 0:
        raise ValueError("n must be a power of 2 (e.g., 1024).")
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H],
                      [H, -H]])
    return H

def generate_codebooks(v: int = 1024, u_wm: int = 128, u_loc: int = 48, seed: int = 42):
    """
    Generate two orthonormal codebooks:
      - D_wm  : (u_wm, v)  for copyright watermark bits
      - D_loc : (u_loc, v) for location-identifier bits

    All rows come from a Hadamard matrix and are normalized by sqrt(v).
    """
    H = hadamard(v)  # (v, v)
    rng = np.random.default_rng(seed)

    total = u_wm + u_loc
    rows = rng.choice(v, size=total, replace=False)  # unique rows => still orthogonal
    D_all = H[rows, :] / np.sqrt(v)

    D_wm = D_all[:u_wm, :]
    D_loc = D_all[u_wm:, :]
    return D_wm, D_loc, rows

# ============================================================
# 2) Location identifier encoding: (s,t) -> 16 bits -> 48 bits
#    - 4 decimal digits: s_tens s_ones t_tens t_ones
#    - each digit -> 4 bits -> total 16 bits
#    - repeat 3 times -> 48 bits
#    - map 0 -> -1, 1 -> +1
# ============================================================

def encode_location_identifier(s: int, t: int) -> np.ndarray:
    """
    Encode (s,t) into a 48-length sequence in {-1,+1}:
      (s,t) -> 4 decimal digits -> 16 bits -> repeat x3 -> 48 bits -> {-1,+1}
    Example: (10,10) -> "0001 0000 0001 0000" repeated 3 times.
    """
    if not (0 <= s <= 99 and 0 <= t <= 99):
        raise ValueError("s and t must be in [0, 99] to fit two decimal digits.")

    digits = [s // 10, s % 10, t // 10, t % 10]
    # each digit must be 0..9 (true given bounds above)
    bits16 = []
    for d in digits:
        b = f"{d:04b}"           # 4-bit binary string
        bits16.extend([int(x) for x in b])

    bits48 = bits16 * 3          # make two extra copies (total 3 copies)
    bits48 = np.array(bits48, dtype=np.int8)

    # map 0->-1, 1->+1
    w_loc = np.where(bits48 == 0, -1.0, 1.0).astype(np.float64)
    return w_loc  # shape (48,)

# ============================================================
# Example usage + saving
# ============================================================

if __name__ == "__main__":
    v = 1024
    D_wm, D_loc, rows = generate_codebooks(v=v, u_wm=128, u_loc=48, seed=42)

    # save both codebooks
    np.save("D_wm_128x1024.npy", D_wm)
    np.save("D_loc_48x1024.npy", D_loc)
    np.save("hadamard_row_indices_used.npy", rows)

    # example location identifier watermark (48 bits in {-1,+1})
    s, t = 10, 10
    W_loc = encode_location_identifier(s, t)
    np.save("W_loc_example_48bits.npy", W_loc)

    print("Saved:")
    print("  D_wm_128x1024.npy  shape:", D_wm.shape)
    print("  D_loc_48x1024.npy  shape:", D_loc.shape)
    print("  W_loc_example_48bits.npy shape:", W_loc.shape, "for location", (s, t))
    print(D_wm)
    print(D_loc)
    print(W_loc)

    