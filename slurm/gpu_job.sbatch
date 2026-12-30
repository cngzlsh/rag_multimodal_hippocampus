#!/bin/bash
# Run one command on a single GPU. Submit from the repository root, for example:
#   mkdir -p logs
#   sbatch slurm/gpu_job.sbatch python scripts/eval.py --run-name base --split val
#
# CHANGE ME: `sinfo -o "%P %G"` lists your cluster's partitions and GPU names.
##SBATCH --partition=CHANGE_ME
#SBATCH --job-name=rag-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rag-train
export TOKENIZERS_PARALLELISM=false

nvidia-smi --query-gpu=name,memory.total --format=csv
srun "$@"
