"""
Generate all figures for the CS 2050 final project report.
Run from the project root: python report/generate_plots.py
"""

import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

REPORT_DIR = os.path.join(os.path.dirname(__file__))

# ── raw data ─────────────────────────────────────────────────────────────────

serial_sizes  = [512, 1024, 2048, 4096]
serial_times  = [10.720331, 42.833246, 170.405901, 685.444941]   # ms/iter

omp_threads   = [1, 2, 4, 8, 16]
omp_times     = [512.998008, 509.532501, 254.824906, 127.716408, 64.161196]  # ms/iter, 4096²

mpi_ranks     = [1, 2, 4, 8, 16]
mpi_times     = [1495.790928, 419.858710, 244.467400, 139.732118, 126.133974]  # ms/iter, 4096²

cuda_sizes    = [512, 1024, 2048, 4096]
cuda_times    = [0.009482, 0.031293, 0.114543, 0.464650]   # ms/iter

scipy_sizes   = [512, 1024, 2048, 4096]
scipy_times   = [6.494763, 25.774098, 104.842741, 433.561171]  # ms/iter

# ── helpers ───────────────────────────────────────────────────────────────────

def save(fig, name):
    path = os.path.join(REPORT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {path}")


COLORS = {
    "serial":  "#2c7bb6",
    "openmp":  "#d7191c",
    "mpi":     "#fdae61",
    "cuda":    "#1a9641",
    "scipy":   "#762a83",
}

# ── Figure 1: serial image-size scaling ──────────────────────────────────────

pixels = [s * s for s in serial_sizes]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(serial_sizes, serial_times, "o-", color=COLORS["serial"], lw=2)
axes[0].set_xlabel("Image side length (pixels)")
axes[0].set_ylabel("Average time per iteration (ms)")
axes[0].set_title("Serial: runtime vs image size")
axes[0].set_xticks(serial_sizes)
axes[0].grid(True, alpha=0.3)

# log-log for complexity slope
axes[1].loglog(pixels, serial_times, "o-", color=COLORS["serial"], lw=2)
ideal_x = np.array(pixels, dtype=float)
ideal_y = serial_times[0] * (ideal_x / pixels[0])
axes[1].loglog(ideal_x, ideal_y, "--", color="gray", label="ideal O(N²)")
axes[1].set_xlabel("Total pixels (N²)")
axes[1].set_ylabel("Average time per iteration (ms)")
axes[1].set_title("Serial: log-log complexity")
axes[1].legend()
axes[1].grid(True, which="both", alpha=0.3)

fig.tight_layout()
save(fig, "fig1_serial_scaling.png")

# ── Figure 2: OpenMP strong scaling ──────────────────────────────────────────

omp_speedup = [omp_times[0] / t for t in omp_times]
ideal_speedup = list(omp_threads)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(omp_threads, omp_times, "o-", color=COLORS["openmp"], lw=2, label="OpenMP")
axes[0].set_xlabel("Threads")
axes[0].set_ylabel("Average time per iteration (ms)")
axes[0].set_title("OpenMP strong scaling: runtime (4096×4096)")
axes[0].set_xticks(omp_threads)
axes[0].grid(True, alpha=0.3)

axes[1].plot(omp_threads, omp_speedup, "o-", color=COLORS["openmp"], lw=2, label="OpenMP speedup")
axes[1].plot(omp_threads, ideal_speedup, "--", color="gray", label="Ideal linear speedup")
axes[1].set_xlabel("Threads")
axes[1].set_ylabel("Speedup (vs 1 thread)")
axes[1].set_title("OpenMP strong scaling: speedup (4096×4096)")
axes[1].set_xticks(omp_threads)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
save(fig, "fig2_openmp_scaling.png")

# ── Figure 3: MPI strong scaling ─────────────────────────────────────────────

mpi_speedup = [mpi_times[0] / t for t in mpi_times]
ideal_mpi   = list(mpi_ranks)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(mpi_ranks, mpi_times, "o-", color=COLORS["mpi"], lw=2)
axes[0].set_xlabel("MPI ranks")
axes[0].set_ylabel("Average time per iteration (ms)")
axes[0].set_title("MPI strong scaling: runtime (4096×4096)")
axes[0].set_xticks(mpi_ranks)
axes[0].grid(True, alpha=0.3)

axes[1].plot(mpi_ranks, mpi_speedup, "o-", color=COLORS["mpi"], lw=2, label="MPI speedup")
axes[1].plot(mpi_ranks, ideal_mpi, "--", color="gray", label="Ideal linear speedup")
axes[1].set_xlabel("MPI ranks")
axes[1].set_ylabel("Speedup (vs 1 rank)")
axes[1].set_title("MPI strong scaling: speedup (4096×4096)")
axes[1].set_xticks(mpi_ranks)
axes[1].legend()
axes[1].grid(True, alpha=0.3)

fig.tight_layout()
save(fig, "fig3_mpi_scaling.png")

# ── Figure 4: all implementations compared at 4096×4096 ──────────────────────

labels = ["Serial", "OMP\n16 thr", "MPI\n16 ranks", "CUDA", "SciPy"]
times_4096 = [685.444941, 64.161196, 126.133974, 0.464650, 433.561171]
colors_bar = [COLORS["serial"], COLORS["openmp"], COLORS["mpi"],
              COLORS["cuda"], COLORS["scipy"]]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# linear scale
axes[0].bar(labels, times_4096, color=colors_bar, edgecolor="black", linewidth=0.5)
axes[0].set_ylabel("Average time per iteration (ms)")
axes[0].set_title("All implementations at 4096×4096 (linear scale)")
axes[0].grid(True, axis="y", alpha=0.3)

# log scale
axes[1].bar(labels, times_4096, color=colors_bar, edgecolor="black", linewidth=0.5)
axes[1].set_yscale("log")
axes[1].set_ylabel("Average time per iteration (ms, log scale)")
axes[1].set_title("All implementations at 4096×4096 (log scale)")
axes[1].grid(True, axis="y", alpha=0.3, which="both")

fig.tight_layout()
save(fig, "fig4_comparison.png")

# ── Figure 5: CUDA size scaling vs serial ────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(cuda_sizes, cuda_times,   "o-", color=COLORS["cuda"],   lw=2, label="CUDA")
axes[0].plot(serial_sizes, serial_times, "s-", color=COLORS["serial"], lw=2, label="Serial")
axes[0].plot(scipy_sizes, scipy_times,  "^-", color=COLORS["scipy"],  lw=2, label="SciPy")
axes[0].set_xlabel("Image side length (pixels)")
axes[0].set_ylabel("Average time per iteration (ms)")
axes[0].set_title("CUDA vs Serial vs SciPy scaling")
axes[0].set_xticks(cuda_sizes)
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# speedup of CUDA over serial
cuda_speedup_vs_serial = [s / c for s, c in zip(serial_times, cuda_times)]
axes[1].plot(cuda_sizes, cuda_speedup_vs_serial, "o-", color=COLORS["cuda"], lw=2)
axes[1].set_xlabel("Image side length (pixels)")
axes[1].set_ylabel("Speedup over serial C++")
axes[1].set_title("CUDA speedup over serial")
axes[1].set_xticks(cuda_sizes)
axes[1].grid(True, alpha=0.3)
for x, y in zip(cuda_sizes, cuda_speedup_vs_serial):
    axes[1].annotate(f"{y:.0f}×", (x, y), textcoords="offset points",
                     xytext=(0, 8), ha="center", fontsize=9)

fig.tight_layout()
save(fig, "fig5_cuda_speedup.png")

# ── Figure 6: efficiency plot (OpenMP + MPI) ─────────────────────────────────

omp_eff = [s / p * 100 for s, p in zip(omp_speedup, omp_threads)]
mpi_eff = [s / p * 100 for s, p in zip(mpi_speedup, mpi_ranks)]

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(omp_threads, omp_eff, "o-", color=COLORS["openmp"], lw=2, label="OpenMP efficiency")
ax.plot(mpi_ranks,  mpi_eff, "s-", color=COLORS["mpi"],    lw=2, label="MPI efficiency")
ax.axhline(100, linestyle="--", color="gray", label="100% (ideal)")
ax.set_xlabel("Processes / threads")
ax.set_ylabel("Parallel efficiency (%)")
ax.set_title("Parallel efficiency: OpenMP vs MPI (4096×4096)")
ax.set_xticks([1, 2, 4, 8, 16])
ax.set_ylim(0, 120)
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
save(fig, "fig6_efficiency.png")

# ── Figure 7: weak scaling (OpenMP + MPI) ────────────────────────────────────
# Generated after running run_openmp_weak.slurm and run_mpi_weak.slurm.

def _read_weak_csv(path, key_col, time_col):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append((int(row[key_col]), float(row[time_col])))
    rows.sort()
    return [r[0] for r in rows], [r[1] for r in rows]

_omp_weak_path = os.path.join("..", "openmp", "weak_results.csv") \
    if os.path.basename(os.getcwd()) == "report" \
    else "openmp/weak_results.csv"
_mpi_weak_path = os.path.join("..", "mpi", "mpi_weak_results.csv") \
    if os.path.basename(os.getcwd()) == "report" \
    else "mpi/mpi_weak_results.csv"

if os.path.exists(_omp_weak_path) and os.path.exists(_mpi_weak_path):
    omp_w_threads, omp_w_times = _read_weak_csv(_omp_weak_path, "threads", "time_ms")
    mpi_w_ranks,   mpi_w_times = _read_weak_csv(_mpi_weak_path, "ranks",   "time_ms")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(omp_w_threads, omp_w_times, "o-", color=COLORS["openmp"], lw=2, label="OpenMP")
    axes[0].axhline(omp_w_times[0], linestyle="--", color="gray", label="Ideal (flat)")
    axes[0].set_xlabel("Threads")
    axes[0].set_ylabel("Average time per iteration (ms)")
    axes[0].set_title("OpenMP weak scaling\n(256 rows/thread × 4096 wide)")
    axes[0].set_xticks(omp_w_threads)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(mpi_w_ranks, mpi_w_times, "s-", color=COLORS["mpi"], lw=2, label="MPI")
    axes[1].axhline(mpi_w_times[0], linestyle="--", color="gray", label="Ideal (flat)")
    axes[1].set_xlabel("MPI ranks")
    axes[1].set_ylabel("Average time per iteration (ms)")
    axes[1].set_title("MPI weak scaling\n(256 rows/rank × 4096 wide)")
    axes[1].set_xticks(mpi_w_ranks)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    save(fig, "fig7_weak_scaling.png")
else:
    missing = [p for p in [_omp_weak_path, _mpi_weak_path] if not os.path.exists(p)]
    print(f"Skipping fig7_weak_scaling.png — missing: {', '.join(missing)}")
    print("Run openmp/run_openmp_weak.slurm and mpi/run_mpi_weak.slurm first.")

print("All figures saved.")
