#!/bin/bash
#SBATCH --job-name=conv_omp_weak
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --output=logs/openmp_weak_%j.out
#SBATCH --error=logs/openmp_weak_%j.err

set -euo pipefail

. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "Job ID: $SLURM_JOB_ID"
echo "Running on host: $(hostname)"
echo "Weak scaling: each thread processes 256 rows x 4096 columns = 1M pixels"

rm -rf build
cmake -B build .
cmake --build build

EXE="build/openmp/convolution_omp"
echo "Using executable: $EXE"

RESULTS_FILE="openmp/weak_results.csv"
echo "threads,width,height,filter,iterations,time_ms,checksum" > "$RESULTS_FILE"

for THREADS in 1 2 4 8 16; do
    HEIGHT=$((256 * THREADS))
    echo "Running with $THREADS thread(s), image 4096x${HEIGHT}"
    export OMP_NUM_THREADS=$THREADS

    srun --cpus-per-task=$THREADS --cpu-bind=cores ./"$EXE" \
        --mode synthetic \
        --width 4096 \
        --height $HEIGHT \
        --filter gaussian5 \
        --iterations 20 \
    | grep '^CSV,' \
    | sed 's/^CSV,//' >> "$RESULTS_FILE"
done

echo "Done. Results written to $RESULTS_FILE"
