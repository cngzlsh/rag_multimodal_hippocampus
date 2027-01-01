#!/bin/bash
# Run one command on a single GPU. Submit from the repository root, for example:
#   mkdir -p logs
#   sbatch slurm/gpu_job.sbatch python scripts/eval.py --run-name base --split val
#
# Set up for UCL Myriad, whose docs request GPUs through --gres without naming a partition.
# On another cluster, change the GPU name and modules, and add --partition if needed.
#SBATCH --job-name=rag-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1,tmpfs:20G
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

# Load modules before `set -u`, which module scripts may not support.
module purge
module load ucl-stack/2026-07
module load python/3.11.6/gcc-12.3.0

set -euo pipefail
source "$HOME/venvs/rag-train/bin/activate"
export TOKENIZERS_PARALLELISM=false
# Transformers otherwise downloads optional GPU kernels during the job, which fails offline.
export USE_HUB_KERNELS=NO

nvidia-smi --query-gpu=name,memory.total --format=csv
srun "$@"
