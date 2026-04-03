import numpy as np

def _even_positions(n: int, r: int) -> np.ndarray:
    """
    Choose r indices in [0..n-1] as evenly as possible.
    Matches the paper idea: distribute the +1 blocks evenly.
    A simple stable rule that reproduces the paper's example:
        pos_k = floor((k * n) / r) - 1,  k=1..r
    """
    if r <= 0:
        return np.array([], dtype=np.int64)
    if r > n:
        raise ValueError("r cannot be larger than n.")

    pos = np.array([int(np.floor((k * n) / r) - 1) for k in range(1, r + 1)], dtype=np.int64)
    pos = np.clip(pos, 0, n - 1)

    # If duplicates ever happen (rare), fall back to linspace-based positions
    if len(np.unique(pos)) != len(pos):
        pos = np.linspace(0, n - 1, r).round().astype(np.int64)
        pos = np.unique(pos)
        # If still short (because of duplicates), fill missing indices
        if len(pos) < r:
            missing = [i for i in range(n) if i not in set(pos)]
            pos = np.concatenate([pos, np.array(missing[: (r - len(pos))], dtype=np.int64)])
        pos = np.sort(pos)

    return np.sort(pos)

def vbp_sizes(N: int, n: int) -> np.ndarray:
    """
    Variable Block-size Partitioning sizes for one dimension.
    Returns an array of length n; elements are either b or b+1.
      b = floor(N/n), r = N mod n
      r entries are b+1, (n-r) entries are b
    The r entries are spread evenly across indices.
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    if N <= 0:
        raise ValueError("N must be positive.")

    b = N // n
    r = N % n

    sizes = np.full(n, b, dtype=np.int64)
    if r > 0:
        pos = _even_positions(n, r)
        sizes[pos] += 1

    # Safety check: sums exactly to N
    if int(sizes.sum()) != int(N):
        raise RuntimeError(f"VBP sizes sum mismatch: sum={sizes.sum()} != N={N}")
    return sizes

def vbp_partition(img: np.ndarray, n: int = 32):
    """
    Partition image into n×n blocks with VBP (no resizing/interpolation).

    Returns:
      blocks: list[list[np.ndarray]] of shape (n,n), each block is a view/copy of img
      sizes_h: (n,) heights
      sizes_w: (n,) widths
    Works for grayscale (H,W) or color (H,W,C).
    """
    if img.ndim not in (2, 3):
        raise ValueError("img must be 2D (H,W) or 3D (H,W,C).")

    H, W = img.shape[0], img.shape[1]
    sizes_h = vbp_sizes(H, n)
    sizes_w = vbp_sizes(W, n)

    y_starts = np.concatenate(([0], np.cumsum(sizes_h)[:-1]))
    x_starts = np.concatenate(([0], np.cumsum(sizes_w)[:-1]))

    blocks = []
    for i in range(n):
        row_blocks = []
        y0 = int(y_starts[i])
        y1 = y0 + int(sizes_h[i])
        for j in range(n):
            x0 = int(x_starts[j])
            x1 = x0 + int(sizes_w[j])
            row_blocks.append(img[y0:y1, x0:x1].copy())
        blocks.append(row_blocks)

    return blocks, sizes_h, sizes_w

def vbp_merge(blocks, sizes_h: np.ndarray, sizes_w: np.ndarray) -> np.ndarray:
    """
    Merge blocks back into the full image (inverse of vbp_partition).
    """
    n = len(blocks)
    H = int(sizes_h.sum())
    W = int(sizes_w.sum())

    # Determine if color or grayscale from first block
    first = blocks[0][0]
    if first.ndim == 2:
        out = np.zeros((H, W), dtype=first.dtype)
    else:
        out = np.zeros((H, W, first.shape[2]), dtype=first.dtype)

    y_starts = np.concatenate(([0], np.cumsum(sizes_h)[:-1]))
    x_starts = np.concatenate(([0], np.cumsum(sizes_w)[:-1]))

    for i in range(n):
        y0 = int(y_starts[i])
        y1 = y0 + int(sizes_h[i])
        for j in range(n):
            x0 = int(x_starts[j])
            x1 = x0 + int(sizes_w[j])
            out[y0:y1, x0:x1] = blocks[i][j]

    return out

if __name__ == "__main__":
    # Quick sanity example: 514 with n=32 -> 2 blocks of 17, 30 blocks of 16
    sizes = vbp_sizes(514, 32)
    unique, counts = np.unique(sizes, return_counts=True)
    print("Sizes unique values:", dict(zip(unique.tolist(), counts.tolist())))
    print("Sum:", sizes.sum())


    import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

# --- YOUR VBP FUNCTIONS ---
def _even_positions(n: int, r: int) -> np.ndarray:
    if r <= 0: return np.array([], dtype=np.int64)
    pos = np.array([int(np.floor((k * n) / r) - 1) for k in range(1, r + 1)], dtype=np.int64)
    pos = np.clip(pos, 0, n - 1)
    if len(np.unique(pos)) != len(pos):
        pos = np.unique(np.linspace(0, n - 1, r).round().astype(np.int64))
        if len(pos) < r:
            missing = [i for i in range(n) if i not in set(pos)]
            pos = np.concatenate([pos, np.array(missing[: (r - len(pos))], dtype=np.int64)])
    return np.sort(pos)

def vbp_sizes(N: int, n: int) -> np.ndarray:
    b, r = N // n, N % n
    sizes = np.full(n, b, dtype=np.int64)
    if r > 0:
        sizes[_even_positions(n, r)] += 1
    return sizes

def vbp_partition(img: np.ndarray, n: int = 32):
    H, W = img.shape[:2]
    sizes_h, sizes_w = vbp_sizes(H, n), vbp_sizes(W, n)
    y_starts = np.concatenate(([0], np.cumsum(sizes_h)[:-1]))
    x_starts = np.concatenate(([0], np.cumsum(sizes_w)[:-1]))
    
    blocks = []
    for i in range(n):
        row_blocks = []
        y0, y1 = y_starts[i], y_starts[i] + sizes_h[i]
        for j in range(n):
            x0, x1 = x_starts[j], x_starts[j] + sizes_w[j]
            row_blocks.append(img[y0:y1, x0:x1].copy())
        blocks.append(row_blocks)
    return blocks, sizes_h, sizes_w

# --- EXECUTION & PLOTTING ---
def process_and_plot(image_path, grid_n=32):
    try:
        # Load image
        img = np.array(Image.open(image_path))
        
        # Apply VBP
        blocks, sh, sw = vbp_partition(img, n=grid_n)
        
        # Calculate grid lines for plotting
        y_lines = np.cumsum(sh)
        x_lines = np.cumsum(sw)
        
        plt.figure(figsize=(12, 8))
        plt.imshow(img)
        
        # Draw the VBP grid
        # We use a thin line to see the small pixel differences
        for y in y_lines[:-1]:
            plt.axhline(y, color='red', lw=0.5, alpha=0.7)
        for x in x_lines[:-1]:
            plt.axvline(x, color='red', lw=0.5, alpha=0.7)
            
        plt.title(f"VBP Partitioning ({grid_n}x{grid_n}) on Sunrise")
        plt.axis('off')
        plt.tight_layout()
        plt.show()
        
        print(f"Image Resolution: {img.shape[1]}x{img.shape[0]}")
        print(f"Height blocks: {dict(zip(*np.unique(sh, return_counts=True)))}")
        print(f"Width blocks: {dict(zip(*np.unique(sw, return_counts=True)))}")

    except FileNotFoundError:
        print(f"Error: Could not find '{image_path}'. Please check the path.")

if __name__ == "__main__":
    process_and_plot("images/redhead.png", grid_n=32)