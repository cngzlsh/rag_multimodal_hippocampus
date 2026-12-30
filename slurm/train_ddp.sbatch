#!/bin/bash
# Train on two GPUs of one node. Submit from the repository root:
#   mkdir -p logs
#   sbatch slurm/train_ddp.sbatch scripts/train_lora.py --run-name lora_main
#   sbatch slurm/train_ddp.sbatch scripts/train_ddp.py --run-name ddp_2gpu
#
# CHANGE ME: `sinfo -o "%P %G"` lists your cluster's partitions and GPU names.
##SBATCH --partition=CHANGE_ME
#SBATCH --job-name=rag-ddp
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2

set -euo pipefail
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate rag-train
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4  # 8 CPUs shared by 2 processes

nvidia-smi --query-gpu=name,memory.total --format=csv

torchrun --standalone --nproc_per_node=2 "$@"
