#!/bin/bash
#SBATCH --job-name=conv_serial
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:15:00
#SBATCH --output=serial_baseline_%j.out
#SBATCH --error=serial_baseline_%j.err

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

EXE="build/serial/convolution_serial"

echo "Using executable: $EXE"

RESULTS_FILE="serial/serial_results.csv"
echo "width,height,filter,iterations,time_ms,checksum" > "$RESULTS_FILE"

for SIZE in 512 1024 2048 4096; do
    echo "Running ${SIZE}x${SIZE}"
    srun -n 1 -c 1 ./"$EXE" \
        --mode synthetic \
        --width "$SIZE" \
        --height "$SIZE" \
        --filter gaussian5 \
        --iterations 10 \
    | tee /dev/stderr \
    | grep '^CSV,' \
    | sed 's/^CSV,//' >> "$RESULTS_FILE"
done

echo "Done. Results written to $RESULTS_FILE"
