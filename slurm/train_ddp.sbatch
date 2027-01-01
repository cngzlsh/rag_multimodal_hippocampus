#!/bin/bash
# Train on two GPUs of one node. Submit from the repository root:
#   mkdir -p logs
#   sbatch slurm/train_ddp.sbatch scripts/train_lora.py --run-name lora_main
#   sbatch slurm/train_ddp.sbatch scripts/train_ddp.py --run-name ddp_2gpu
#
# Set up for UCL Myriad, whose docs request GPUs through --gres without naming a partition.
# On another cluster, change the GPU name and modules, and add --partition if needed.
#SBATCH --job-name=rag-ddp
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:2,tmpfs:20G

# Load modules before `set -u`, which module scripts may not support.
module purge
module load ucl-stack/2026-07
module load python/3.11.6/gcc-12.3.0

set -euo pipefail
source "$HOME/venvs/rag-train/bin/activate"
export TOKENIZERS_PARALLELISM=false
# Transformers otherwise downloads optional GPU kernels during the job, which fails offline.
export USE_HUB_KERNELS=NO
export OMP_NUM_THREADS=4  # 8 CPUs shared by 2 processes

nvidia-smi --query-gpu=name,memory.total --format=csv

torchrun --standalone --nproc_per_node=2 "$@"
