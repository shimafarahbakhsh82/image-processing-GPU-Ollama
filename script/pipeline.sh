#!/bin/bash
#SBATCH --job-name=pipeline
#SBATCH --account=project_2017020
#SBATCH --partition=gpu
#SBATCH --time=06:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:v100:1
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

set -e

echo "Job started at: $(date)"
echo "Running on node: $(hostname)"

# -----------------------------
# Environment
# -----------------------------
source /users/farahbas/puhti_env.sh
module load python-data/3.10-24.04

# -----------------------------
# Ollama setup
# -----------------------------
OLLAMA_SCRATCH=/scratch/project_2017020/farahbas/ollama
export OLLAMA_MODELS=${OLLAMA_SCRATCH}/models
export PATH=/scratch/project_2017020/farahbas/bin:$PATH

mkdir -p ${OLLAMA_SCRATCH}/logs

# -----------------------------
# Start Ollama
# -----------------------------
echo "Starting Ollama server..."
ollama serve > ${OLLAMA_SCRATCH}/logs/${SLURM_JOB_ID}.log 2>&1 &
OLLAMA_PID=$!

# -----------------------------
# Wait for server
# -----------------------------
echo "Waiting for Ollama server..."
until ollama list >/dev/null 2>&1; do
    sleep 5
done
echo "Ollama server is up."

# -----------------------------
# WARMUP (VERY IMPORTANT)
# -----------------------------
echo "Warming up llava model..."
ollama pull ministral-3:3b
ollama run ministral-3:3b "Describe a cat in one sentence." >/dev/null

echo "Model is warm."

# -----------------------------
# Python deps
# -----------------------------
python3 -m pip install --user numpy pandas pathlib ollama pillow

# -----------------------------
# Run pipeline
# -----------------------------
python3 /users/farahbas/scratch/project_2017020/farahbas/scripts/image_search_project.py \
    batch \
    /users/farahbas/scratch/project_2017020/farahbas/scripts/images.txt \
    /users/farahbas/scratch/project_2017020/farahbas/scripts/model.csv

# -----------------------------
# Cleanup
# -----------------------------
echo "Stopping Ollama (PID $OLLAMA_PID)"
kill $OLLAMA_PID

echo "Job finished at: $(date)"
