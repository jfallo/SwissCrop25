#!/usr/bin/bash -l

#SBATCH --job-name=run_adversarial
#SBATCH --time=0-08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --array=0
#SBATCH --output=logs/%x_%A_%a.out

module load apptainer

cd $HOME/SwissCrop25
export OMP_NUM_THREADS=1

SEEDS=(42 43 44)
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

apptainer exec --nv conda.sif python src/train_uda.py \
    --seed $SEED --res_dir storage/adversarial/seed$SEED \
    --num_workers $((SLURM_CPUS_PER_TASK - 1)) \
    --use_tpe --use_thermal_subsampling \
    --use_class_balance_loss \
    --adversarial_head \
    --wandb_mode offline
