#!/bin/bash

#SBATCH --job-name=query
#SBATCH --account=project_2017020
#SBATCH --partition=gpu
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:v100:1
#SBATCH --output=slurm-query-%j.out
#SBATCH --error=slurm-query-%j.err

# -----------------------------
# Environment
# -----------------------------
source /users/farahbas/puhti_env.sh
module load python-data/3.10-24.04

# -----------------------------
# Ollama paths
# -----------------------------
export OLLAMA_MODELS=/scratch/project_2017020/farahbas/ollama/models
export PATH=/scratch/project_2017020/farahbas/ollama/bin:$PATH

# -----------------------------
# Start Ollama
# -----------------------------
ollama serve > /scratch/project_2017020/farahbas/ollama/logs/query-${SLURM_JOB_ID}.log 2>&1 &
OLLAMA_PID=$!

# Wait until ready
until ollama list >/dev/null 2>&1; do
    sleep 5
done

# -----------------------------
# Run search
# -----------------------------
python3 /users/farahbas/scratch/project_2017020/farahbas/scripts/search_by_name_image_html.py \
  "a bear walking in the forest" \
  /users/farahbas/scratch/project_2017020/farahbas/scripts/model.csv

# -----------------------------
# Cleanup
# -----------------------------
kill $OLLAMA_PID
