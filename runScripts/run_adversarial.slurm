#!/usr/bin/bash -l

#SBATCH --job-name=run_adversarial
#SBATCH --time=0-12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --output=logs/%x_%j.out

module load apptainer

cd $HOME/SwissCrop25
export OMP_NUM_THREADS=1

apptainer exec --nv conda.sif python src/train.py \
    --seed 42 --res_dir storage/adversarial/std2 \
    --num_workers $((SLURM_CPUS_PER_TASK - 1)) \
    --use_tpe --use_temp_subsampling \
    --use_class_balance_loss \
    --adversarial_head \
    --wandb --wandb_group adversarial --wandb_name std2
