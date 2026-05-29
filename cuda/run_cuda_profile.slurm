#!/bin/bash
#SBATCH --job-name=conv_cuda_profile
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --partition=gpu
#SBATCH --output=logs/cuda_profile_%j.out
#SBATCH --error=logs/cuda_profile_%j.err

set -euo pipefail

. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050-gpu

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "Job ID: $SLURM_JOB_ID"
echo "Running on host: $(hostname)"

echo "Compiling CUDA..."
nvcc -O3 -std=c++17 cuda/convolution.cu -o cuda/convolution_cuda

EXE="cuda/convolution_cuda"

echo ""
echo "=== Nsight Systems: kernel timeline + API summary (4096x4096, 10 iterations) ==="
nsys profile \
    --stats=true \
    --trace=cuda \
    --output=cuda/nsys_4096 \
    ./"$EXE" \
        --mode synthetic \
        --width 4096 \
        --height 4096 \
        --filter gaussian5 \
        --iterations 10

echo ""
echo "Done. Nsight Systems report saved to cuda/nsys_4096.nsys-rep"
