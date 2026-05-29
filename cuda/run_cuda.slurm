#!/bin/bash
#SBATCH --job-name=conv_cuda
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --partition=gpu
#SBATCH --output=cuda_results_%j.out
#SBATCH --error=cuda_results_%j.err

set -euo pipefail

. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu

cd "$SLURM_SUBMIT_DIR"

echo "Job ID: $SLURM_JOB_ID"
echo "Running on host: $(hostname)"
echo "Submit dir: $SLURM_SUBMIT_DIR"

echo "Compiling CUDA..."
nvcc -O3 -std=c++17 cuda/convolution.cu -o cuda/convolution_cuda

EXE="cuda/convolution_cuda"
echo "Using executable: $EXE"

# Correctness check
echo "--- Correctness check ---"
./"$EXE" \
    --mode synthetic \
    --width 512 \
    --height 512 \
    --filter gaussian5 \
    --iterations 1 \
    --check

RESULTS_FILE="cuda/cuda_results.csv"
echo "width,height,filter,iterations,time_ms,checksum" > "$RESULTS_FILE"

for SIZE in 512 1024 2048 4096; do
    echo "Running ${SIZE}x${SIZE}"
    ./"$EXE" \
        --mode synthetic \
        --width "$SIZE" \
        --height "$SIZE" \
        --filter gaussian5 \
        --iterations 50 \
    | tee /dev/stderr \
    | grep '^CSV,' \
    | sed 's/^CSV,//' >> "$RESULTS_FILE"
done

echo "Done. Results written to $RESULTS_FILE"
