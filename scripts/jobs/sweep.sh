#!/bin/bash
#SBATCH --array=0-8%2
#SBATCH --output=output/jobs/job_%A_%a.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -c 1

lrs=(0.0001 0.0003 0.001)
widths=(16 32 64)
i=$SLURM_ARRAY_TASK_ID

bash scripts/jobs/train.sh --experiment-name tune-optim \
  --learning-rate "${lrs[i/3]}" --hidden-channels "${widths[i%3]}"
