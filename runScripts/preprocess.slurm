#!/usr/bin/bash -l

#SBATCH --job-name=preprocess
#SBATCH --time=0-01:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --output=logs/%x/%j.out

set -e
module load apptainer

apptainer exec conda.sif python src/preprocess.py
