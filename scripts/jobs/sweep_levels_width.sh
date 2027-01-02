#!/bin/bash
#SBATCH --array=0-26%2
#SBATCH --output=output/jobs/job_%A_%a.out
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH -c 1

lvls=(2 3 4)
widths=(16 32 64)
seeds=(0 1 2)

i=$SLURM_ARRAY_TASK_ID
seed=$(( i % 3 ));     i=$(( i / 3 ))
width=$(( i % 3 ));    i=$(( i / 3 ))
lvl=$(( i % 3 ))

bash scripts/jobs/train.sh --experiment-name tune-unet-levels-width \
  --architecture unet \
  --learning-rate 0.001 \
  --batch-size 16 \
  --epochs 100 \
  --levels "${lvls[lvl]}" \
  --hidden-channels "${widths[width]}" \
  --seed "${seeds[seed]}"
