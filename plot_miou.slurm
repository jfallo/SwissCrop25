#!/bin/bash

#SBATCH --job-name=plot_miou
#SBATCH --time=00:15:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/%x/%j.log

set -e
module load apptainer

apptainer exec --nv conda.sif python get_res.py --res_dir storage/baseline/cgdd_t3s/seed42/
apptainer exec --nv conda.sif python plot_miou.py