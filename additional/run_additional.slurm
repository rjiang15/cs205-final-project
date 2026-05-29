#!/usr/bin/env bash
#SBATCH --job-name=conv_scipy
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:20:00
#SBATCH --output=logs/additional_%j.out
#SBATCH --error=logs/additional_%j.err

. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "Job ID: $SLURM_JOB_ID"
echo "Running on host: $(hostname)"
python3 --version

echo "--- Correctness check ---"
python3 additional/convolution.py \
    --width 512 \
    --height 512 \
    --filter gaussian5 \
    --iterations 1 \
    --check

RESULTS_FILE="additional/scipy_results.csv"
echo "framework,width,height,filter,iterations,time_ms,checksum" > "$RESULTS_FILE"

for SIZE in 512 1024 2048 4096; do
    echo "Running ${SIZE}x${SIZE}..."
    python3 additional/convolution.py \
        --width  "$SIZE" \
        --height "$SIZE" \
        --filter gaussian5 \
        --iterations 20 \
    | grep '^CSV,' \
    | sed 's/^CSV,//' >> "$RESULTS_FILE"
done

echo "Done. Results written to $RESULTS_FILE"
