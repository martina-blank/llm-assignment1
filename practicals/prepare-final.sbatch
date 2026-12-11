#!/bin/bash
#SBATCH --job-name=llm-prepare-final
#SBATCH --account=idea_stud
#SBATCH --partition=hpc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" RAYON_NUM_THREADS="$SLURM_CPUS_PER_TASK"
.venv/bin/python assignment1/code/tools.py split-data --input data/raw/training-data.txt \
  --out data/a1/splits --val-fraction 0.01 --seed 0
.venv/bin/python assignment1/code/tools.py prepare \
  --input data/a1/splits/train.txt --val-input data/a1/splits/val.txt \
  --out data/a1/final --tokenizer data/a1/tokenizer/tokenizer.json
