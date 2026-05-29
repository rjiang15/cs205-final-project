#!/usr/bin/env bash
#SBATCH --job-name=conv_mpi_weak
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/mpi_weak_%j.out
#SBATCH --error=logs/mpi_weak_%j.err

. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

cd "$SLURM_SUBMIT_DIR"
mkdir -p logs

echo "Job ID: $SLURM_JOB_ID"
echo "Running on host: $(hostname)"
echo "Weak scaling: each rank processes 256 rows x 4096 columns = 1M pixels"

cmake -B build .
cmake --build build

EXE="build/mpi/convolution_mpi"
echo "Using executable: $EXE"

SUBMIT_HOME="${HOME}"

RESULTS_FILE="mpi/mpi_weak_results.csv"
echo "ranks,width,height,filter,iterations,time_ms,checksum" > "$RESULTS_FILE"

for NP in 1 2 4 8 16; do
    HEIGHT=$((256 * NP))
    echo "Running with $NP rank(s), image 4096x${HEIGHT}..."

    srun -N $NP -n $NP --export=HOME="${SUBMIT_HOME}",ALL ./"$EXE" \
        --mode synthetic \
        --width 4096 \
        --height $HEIGHT \
        --filter gaussian5 \
        --iterations 20 \
    | grep '^CSV,' \
    | sed 's/^CSV,//' >> "$RESULTS_FILE"
done

echo "Done. Results written to $RESULTS_FILE"
