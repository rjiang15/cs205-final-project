#!/usr/bin/env bash
#SBATCH --job-name=conv_mpi
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --time=00:30:00
#SBATCH --output=logs/mpi_%j.out
#SBATCH --error=logs/mpi_%j.err

. ~/161588/spack/share/spack/setup-env.sh
spack env activate -p CS-2050

cmake -B build .
cmake --build build

mkdir -p logs
echo "ranks,width,height,filter,iterations,time_ms,checksum" > mpi/mpi_results.csv

EXE="build/mpi/convolution_mpi"
echo "Job: $SLURM_JOB_ID, Nodes: $SLURM_NNODES, HOME: $HOME"

# Capture HOME from the batch environment (set correctly on the login/submit node).
# Dynamic compute nodes may lack a local passwd entry, so srun can clear HOME for
# tasks.  Passing it explicitly via --export prevents that.
SUBMIT_HOME="${HOME}"

for NP in 1 2 4 8 16; do
    echo "Running with $NP rank(s)..."
    srun -N $NP -n $NP --export=HOME="${SUBMIT_HOME}",ALL ./"$EXE" \
        --mode synthetic \
        --width 4096 \
        --height 4096 \
        --filter gaussian5 \
        --iterations 20 \
    | grep '^CSV,' \
    | sed 's/^CSV,//' >> mpi/mpi_results.csv
done

echo "Done. Results written to mpi/mpi_results.csv"
