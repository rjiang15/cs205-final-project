"""
2D convolution using SciPy as the additional implementation.

scipy.ndimage.correlate dispatches to optimized C routines, exposing a
high-level Python API while still leveraging fast CPU convolution.

Usage:
    python convolution.py --width W --height H --filter FILTER --iterations N [--check]
"""

import argparse
import time
import sys
import numpy as np
from scipy.ndimage import correlate

KERNELS = {
    "box3": (3, [1/9]*9),
    "gaussian3": (3, [
        1/16, 2/16, 1/16,
        2/16, 4/16, 2/16,
        1/16, 2/16, 1/16,
    ]),
    "gaussian5": (5, [
        1/273,  4/273,  7/273,  4/273, 1/273,
        4/273, 16/273, 26/273, 16/273, 4/273,
        7/273, 26/273, 41/273, 26/273, 7/273,
        4/273, 16/273, 26/273, 16/273, 4/273,
        1/273,  4/273,  7/273,  4/273, 1/273,
    ]),
    "sharpen3": (3, [
         0, -1,  0,
        -1,  5, -1,
         0, -1,  0,
    ]),
    "edge3": (3, [
         0, -1,  0,
        -1,  4, -1,
         0, -1,  0,
    ]),
}


def make_synthetic_image(width, height):
    x_idx = np.arange(width, dtype=np.uint32)
    y_idx = np.arange(height, dtype=np.uint32)
    xx, yy = np.meshgrid(x_idx, y_idx)
    values = (13 * xx + 17 * yy + ((xx * 31) ^ (yy * 17))) & 255
    return values.astype(np.float32)


def numpy_convolve(image_np, kernel_weights, ksize):
    """Pure NumPy reference for correctness verification."""
    H, W = image_np.shape
    radius = ksize // 2
    output = np.zeros_like(image_np)
    k = np.array(kernel_weights, dtype=np.float32).reshape(ksize, ksize)
    for ky in range(ksize):
        for kx in range(ksize):
            iy = np.arange(H) + ky - radius
            ix = np.arange(W) + kx - radius
            mask_y = (iy >= 0) & (iy < H)
            mask_x = (ix >= 0) & (ix < W)
            iy_clipped = np.clip(iy, 0, H - 1)
            ix_clipped = np.clip(ix, 0, W - 1)
            contrib = image_np[np.ix_(iy_clipped, ix_clipped)] * k[ky, kx]
            contrib[~mask_y, :] = 0
            contrib[:, ~mask_x] = 0
            output += contrib
    return output


def main():
    parser = argparse.ArgumentParser(description="2D convolution with SciPy")
    parser.add_argument("--width",      type=int, required=True)
    parser.add_argument("--height",     type=int, required=True)
    parser.add_argument("--filter",     type=str, default="gaussian5",
                        choices=list(KERNELS.keys()))
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--check",      action="store_true")
    args = parser.parse_args()

    ksize, kweights = KERNELS[args.filter]
    k = np.array(kweights, dtype=np.float32).reshape(ksize, ksize)

    image_np = make_synthetic_image(args.width, args.height)

    def run():
        return correlate(image_np, k, mode='constant', cval=0.0)

    if args.check:
        ref = numpy_convolve(image_np, kweights, ksize)
        out = run()
        max_diff = float(np.max(np.abs(out - ref)))
        print(f"verification_max_abs_diff: {max_diff:.6f}")

    # Warm-up
    _ = run()

    t0 = time.perf_counter()
    for _ in range(args.iterations):
        out = run()
    t1 = time.perf_counter()

    avg_ms = (t1 - t0) * 1000.0 / args.iterations
    total_sum = float(out.sum())

    print(f"framework: scipy")
    print(f"image_width: {args.width}")
    print(f"image_height: {args.height}")
    print(f"filter: {args.filter}")
    print(f"iterations: {args.iterations}")
    print(f"average_time_ms: {avg_ms:.6f}")
    print(f"checksum: {total_sum:.6f}")
    print(f"CSV,scipy,{args.width},{args.height},{args.filter},{args.iterations},{avg_ms:.6f},{total_sum:.6f}")


if __name__ == "__main__":
    main()
