#!/bin/bash
#SBATCH --array=0-80%1
#SBATCH --output=output/jobs/job_%A_%a.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -c 1

lrs=(0.0001 0.0003 0.001)
batchsizes=(16 32 64)
lvls=(2 3 4)
widths=(16 32 64)

i=$SLURM_ARRAY_TASK_ID
lr=$(( i % 3 ));       i=$(( i / 3 ))
batch=$(( i % 3 ));    i=$(( i / 3 ))
lvl=$(( i % 3 ));      i=$(( i / 3 ))
width=$(( i % 3 ))

bash scripts/jobs/train.sh --experiment-name tune-optim-unet \
  --architecture unet \
  --learning-rate "${lrs[lr]}" \
  --batch-size "${batchsizes[batch]}" \
  --levels "${lvls[lvl]}" \
  --hidden-channels "${widths[width]}"
