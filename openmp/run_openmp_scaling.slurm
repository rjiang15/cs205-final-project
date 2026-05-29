#!/bin/bash
#SBATCH --job-name=conv_openmp_scaling
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --output=openmp_scaling_%j.out
#SBATCH --error=openmp_scaling_%j.err

set -euo pipefail

. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

cd "$SLURM_SUBMIT_DIR"

echo "Job ID: $SLURM_JOB_ID"
echo "Running on host: $(hostname)"
echo "Submit dir: $SLURM_SUBMIT_DIR"

rm -rf build
cmake -B build .
cmake --build build

EXE=""
if [ -x build/convolution_omp ]; then
    EXE="build/convolution_omp"
elif [ -x build/openmp/convolution_omp ]; then
    EXE="build/openmp/convolution_omp"
else
    echo "Could not find convolution_omp executable."
    exit 1
fi

echo "Using executable: $EXE"

RESULTS_FILE="openmp/scaling_results.csv"
echo "threads,width,height,filter,iterations,time_ms,checksum" > "$RESULTS_FILE"

for THREADS in 1 2 4 8 16; do
    echo "Running with $THREADS thread(s)"
    export OMP_NUM_THREADS=$THREADS

    srun --cpus-per-task=$THREADS --cpu-bind=cores ./"$EXE" \
        --mode synthetic \
        --width 4096 \
        --height 4096 \
        --filter gaussian5 \
        --iterations 20 \
    | tee /dev/stderr \
    | grep '^CSV,' \
    | sed 's/^CSV,//' >> "$RESULTS_FILE"
done

echo "Done. Results written to $RESULTS_FILE"