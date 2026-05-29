# Parallel 2D Image Convolution

## Introduction

Image convolution is a method of image modification that modifies each pixel within the original picture by sliding a smaller kernel matrix over it, replacing the original pixel with a weighted sum of its neighbors. Beyond basic filtering like blurs, it also is very useful in computational imaging and deep learning, serving to extract features from images that are passed into a computer. However, it does remain computationally expensive. Doing each pixel sequentially in a basic 4096x4096 photo with a 5x5 kernel would be hundreds of millions of matrix operations. As a result, I picked it for my project.

The algorithm at its core is embarrassingly parallel, since in theory we could compute every output pixel simultaneously. In this project, I mainly focused on the Gaussian 5x5 filter which is:

```
        | 1   4   7   4  1 |
        | 4  16  26  16  4 |
1/273 × | 7  26  41  26  7 |
        | 4  16  26  16  4 |
        | 1   4   7   4  1 |
```

This is supposed to approximate a blur with radius of 1, which smoothes high frequency noise and preserves large scale structure. Boundary pixels will just use 0 padding. The images I passed into my algorithm were artificially generated grayscale images. Five implementations were developed and benchmarked: a serial C++ baseline, an OpenMP shared-memory parallel version, an MPI distributed-memory version, a CUDA GPU-accelerated version, and a Python/SciPy implementation as an additional high-level alternative. GPU execution was additionally analyzed with NVIDIA Nsight Systems.

## Methods

For reproducibility, be sure to activate the CS205 environment:

```bash
. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050
```

and then submit slurm scripts as:

```bash
sbatch serial/run_serial.slurm
sbatch openmp/run_openmp_scaling.slurm
sbatch openmp/run_openmp_weak.slurm
sbatch mpi/run_mpi.slurm
sbatch mpi/run_mpi_weak.slurm
sbatch cuda/run_cuda.slurm
sbatch cuda/run_cuda_profile.slurm
sbatch additional/run_additional.slurm 
```

and the figure generation is from

```bash
python report/generate_plots.py
```

For correctness, each optimized implementation was compared against the serial C++ baseline on the same generated input image. I report the maximum absolute pixelwise difference between outputs, and all implementations matched the baseline within floating-point tolerance.

### Serial

The serial implementation was done in C++ with a triple nested loop over rows, columns, and kernel offsets. Images are stored in row-major order as a vector of floats. The inner loop performs explicit bounds checks rather than clamping, so no fictitious boundary pixels are added to the input buffer. Correctness is also validated by comparing to the baseline.

### OpenMP

The OpenMP version parallelizes the outermost loop over image rows with a pragma of

```cpp
#pragma omp parallel for schedule(static)
for (int y = 0; y < height; ++y) { ... }
```

This is guaranteed to be correct without any extra synchronization because each thread writes to a unique set of output rows, and all threads read from the same immutable input buffer. The static scheduler divides rows into contiguous chunks of equal size, which preserves spatial locality since each thread's rows are adjacent in memory which helps preserve the cache.

### MPI

The MPI strategy has rank 0 generate the full image output, then distributes it with MPI_Scatter. Each of the P ranks gets $\frac{H}{P}$ contiguous rows, where $H$ is the image height. The complication is that convolution is a neighborhood operation: a pixel near the edge of a rank's strip needs input rows that belong to the neighboring rank. Before computing, each rank exchanges these "halo" rows with its immediate neighbors using MPI_Sendrecv such that rank $i$ sends its top rows up to rank $i-1$ and simultaneously receives rank $i-1$'s bottom rows in return, then does the same exchange downward with rank $i+1$. Using `MPI_Sendrecv` for both directions at once avoids the deadlock that would occur if all ranks tried to send before anyone received. Ranks at the image boundary (rank 0 and rank $P-1$) treat the missing halo as zero, consistent with the global zero-padding boundary condition.

Once each rank finishes computing its local output strip, results are collected back to rank 0 with MPI_Gather. Timing is bracketed by MPI_Barrier calls so the reported time captures the true wall-clock latency of the full parallel run, not just the fastest rank. The final gathered output was verified pixel-by-pixel against a serial reference with zero difference.

### CUDA

The CUDA kernel maps one GPU thread to each output pixel, organized in 16×16 thread blocks:

```cuda
const int x = blockIdx.x * blockDim.x + threadIdx.x;
const int y = blockIdx.y * blockDim.y + threadIdx.y;
```

The 25 kernel weights (5×5) are stored in GPU constant memory (`__constant__ float d_kernel[25]`) for fast read purposes. Kernel timing is performed with CUDA events (cudaEventRecord and cudaEventElapsedTime), which measure pure on-device execution time and exclude host–device memory transfers. Correctness is verified by comparing GPU output to a CPU reference implementation.

### SciPy

The SciPy implementation is merely:

```python
from scipy.ndimage import correlate
output = correlate(image_np, kernel, mode='constant', cval=0.0)
```

Under the hood, the correlate function calls optimized C routines. The constant parameter tells SciPy to treat boundaries as 0. It also handles all threading internally. Timing is measured with the time library of python. Correctness is verified with NumPy.

## Results

### Serial

The serial implementation was benchmarked across four image sizes with 10 iterations each. Results are shown in the figure below.

![Serial scaling: runtime and log-log complexity](fig1_serial_scaling.png)

| Image Size  | Time (ms/iter) |
|-------------|---------------|
| 512 × 512   | 10.7          |
| 1024 × 1024 | 42.8          |
| 2048 × 2048 | 170.4         |
| 4096 × 4096 | 685.4         |

As image area quadruples (since each side doubles), runtime also quadruples—confirming $O(N^2)$ complexity. The log-log plot shows a slope of exactly 1.0 against total pixel count. This is the expected behavior for a fixed-size kernel: computation is proportional to image area, with no super-linear growth from cache pressure at these sizes.

### OpenMP

The figure below shows OpenMP strong scaling on a fixed 4096×4096 image across 1 to 16 threads (20 iterations each).

![OpenMP strong scaling](fig2_openmp_scaling.png)

| Threads | Time (ms/iter) | Speedup |
|---------|---------------|---------|
| 1       | 513.0         | 1.00×   |
| 2       | 509.5         | 1.01×   |
| 4       | 254.8         | 2.01×   |
| 8       | 127.7         | 4.02×   |
| 16      | 64.2          | 7.99×   |

The only notable outlier is the 2-thread run, which is basically the same as the 1 thread run. I suspect this is because there might be computational overhead and/or resource sharing on the same core. Otherwise, the other results are as expected with speedup increasing in proportional to the relative amount of threads we have.

For weak scaling, we hold the work per worker constant. The figure below shows the results.

![Weak scaling](fig7_weak_scaling.png)

OpenMP weak scaling is near perfect from 4 to 16 threads since time stays flat regardless of if the total image is 1024×4096 (4 threads) or 4096×4096 (16 threads). Each thread processes exactly the same amount of work with no synchronization or communication overhead beyond the implicit barrier at the loop end. The 2-thread anomaly reappears (2x more work taking 2x longer) too.

### MPI

From the figure above, weak scaling for MPI shows a large increase in time from 1 rank (46 ms) to 16 ranks (82 ms). I suspect this is because of MPI_Scatter, since as the number of ranks grows, the total image distributed by rank 0 grows proportionally, creating a bottleneck at rank 0 even though each rank's compute work is fixed.

For strong MPI scaling, see the figure below.

![MPI strong scaling](fig3_mpi_scaling.png)

| Ranks | Time (ms/iter) | Speedup vs 1-rank MPI | vs Serial |
|-------|---------------|----------------------|-----------|
| 1     | 1495.8        | 1.00×                | 0.46×     |
| 2     | 419.9         | 3.56×                | 1.63×     |
| 4     | 244.5         | 6.12×                | 2.80×     |
| 8     | 139.7         | 10.71×               | 4.91×     |
| 16    | 126.1         | 11.86×               | 5.43×     |

The single-rank MPI time (1495 ms) is 2.18× slower than the serial baseline (685 ms), because `MPI_Scatter` and `MPI_Gather` impose overhead even when communicating with only one rank. With very few ranks, rank 0 has to pass the full image through MPI's communication layer to itself. This inflates the speedup denominator and makes subsequent scaling appear super-linear (3.56× at just 2 ranks). Measured against the serial baseline, MPI achieves a more modest but meaningful 5.43× at 16 ranks.

Otherwise, it seems there are diminishing returns around 16 ranks, since the jump barely saves any time (only 13 ms).

Lastly, with both strong scaling analyses complete, we can compare OpenMP and MPI better via efficiency (speedup / P x 100)

![Parallel efficiency](fig6_efficiency.png)

### CUDA

The figure below shows CUDA compared to the serial and SciPy baselines.

![CUDA speedup vs serial](fig5_cuda_speedup.png)

| Image Size  | CUDA (ms/iter) | Serial (ms/iter) | Speedup  |
|-------------|---------------|-----------------|----------|
| 512 × 512   | 0.0095        | 10.72           | 1,130×   |
| 1024 × 1024 | 0.0313        | 42.83           | 1,369×   |
| 2048 × 2048 | 0.1145        | 170.41          | 1,488×   |
| 4096 × 4096 | 0.4647        | 685.44          | 1,475×   |

Here, the GPU provides substantial speedup at every image size, but it does seem that around 4096 x 4096, the pixels eventually start saturating all the CUDA cores.

### All Implementations

Using only 4096 x 4096 figures, we can compare all methods:

![All implementations comparison](fig4_comparison.png)

| Implementation   | Time (ms/iter) | vs Serial |
|-----------------|---------------|-----------|
| Serial C++      | 685.4         | 1.00×     |
| SciPy (Python)  | 433.6         | 1.58×     |
| MPI (16 ranks)  | 126.1         | 5.43×     |
| OpenMP (16 thr) | 64.2          | 10.68×    |
| CUDA            | 0.465         | 1,475×    |

Interestingly, the Python implementation in SciPy is faster than the serial despite no parallelization strategies from myself, even though Python is typically much slower than C++. Otherwise, OpenMP beats MPI at the same scale on a single node as expected: shared memory avoids the Scatter/Gather overhead that limits MPI, and the row decomposition maps perfectly onto the OpenMP model with no inter-thread communication needed.

## Profiling with Nsight systems

GPU execution was profiled using NVIDIA Nsight Systems on a 4096×4096 convolution with 10 timed iterations. 

| CUDA Call                | Time (%) | Observations                                             |
|--------------------------|----------|----------------------------------------------------------|
| `cudaMemcpyToSymbol`     | 85.7%    | One-time load of 25 kernel weights to constant memory    |
| `cudaMemcpy` (H2D + D2H)| 7.6%     | Transferring the 67 MB image to and from the GPU         |
| `cudaEventSynchronize`   | 5.0%     | CPU waiting for GPU timing events to complete            |
| Kernel launches + other  | 1.7%     | Negligible overhead                                      |

Most of the time cost is cudaMemcpyToSymbol, which loads the 5×5 kernel weights into constant memory. This is a one-time setup cost per program invocation and is entirely excluded from the timed benchmark iterations. Thus, it doesn't matter if it takes a lot of time during the overall API call, since it won't contribute to the per-iteration timing. It also seems to be good design in my opinion, since the bulk of the focus of this algorithm is about the actual process of image convolution, not just loading the kernel weights. And, if this was put in a larger system, a 1 time pre-load is a good sacrifice if the algorithm will be run thousands of times.

The raw numbers from the Nsight Systems report are summarized below:

| Metric | Value | Source |
|--------|-------|--------|
| Kernel avg time | 680 µs | `cuda_gpu_kern_sum` report, Avg (ns) = 679,745 |
| Kernel StdDev | 9 µs | `cuda_gpu_kern_sum` report, StdDev (ns) = 8,670 |
| Kernel instances | 11 (1 warm-up + 10 timed) | `cuda_gpu_kern_sum` report, Instances = 11 |
| H2D image transfer | 5.12 ms | `cuda_gpu_mem_time_sum`, Max (ns) = 5,115,730 |
| D2H image transfer | 5.16 ms | `cuda_gpu_mem_time_sum`, Total (ns) = 5,162,321 |
| Transfer size (each direction) | 67.1 MB | `cuda_gpu_mem_size_sum`, Total (MB) = 67.109 |
| Effective PCIe bandwidth | ~13 GB/s | 67.1 MB ÷ 5.1 ms |

The GPU average time is rather low (680 µs), with a very low standard deviation (9 µs). This means the GPU is producing the same result almost every time, meaning work is likely saturated. For memory transfers, it takes about 5.1 ms for shipping the entire 4096 x 4096 image to and back from the CPU in each direction. In other words, for a single image, the program spends most of its time waiting on the connection between CPU and GPU (the PCIe bus), rather than the actual mathematical computation.

## Conclusion

Overall, I believe this is a successful parallelization strategy of basic 2D image convolution. OpenMP achieved near-ideal shared-memory scaling, reaching 7.99x speedup at 16 threads with 99% efficiency from 4 to 16 threads, because the row-wise decomposition required little communication or synchronization. MPI improved performance by 5.43$\times$ at 16 ranks, but weak scaling revealed a 77% runtime increase due to centralized MPI_Scatter and MPI_Gather overhead. CUDA was by far the fastest implementation with around 1400x speedup, with the bottleneck of data transfer emerging rather than the algorithm itself. Lastly, SciPy ended up still being better than the serial version despite little work and optimization being put into it. Overall, the results show that OpenMP is best suited for simple shared-memory parallelism, MPI requires enough distributed work to offset communication costs, CUDA is excellent when data can remain on the GPU, and high-level libraries in Python can still be on par with C++ while being more readable to human eyes.