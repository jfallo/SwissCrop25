#!/usr/bin/bash -l

#SBATCH --job-name=run_adversary
#SBATCH --time=0-12:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --array=0-5
#SBATCH --output=logs/%x/%A_%a.out

module load apptainer

cd $HOME/SwissCrop25
export OMP_NUM_THREADS=1

SEEDS=(42 43 44)
CONFIGS=("gdd_anom:--adversarial_head" "gdd_seasonal_anom:--adversarial_head --anom_var gdd_seasonal")

N_CONFIGS=${#CONFIGS[@]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / N_CONFIGS))]}
IFS=: read -r NAME FLAGS <<< "${CONFIGS[$((SLURM_ARRAY_TASK_ID % N_CONFIGS))]}"

apptainer exec --nv conda.sif python src/train_uda.py \
    --seed $SEED --res_dir storage/adversary/$NAME/seed$SEED \
    --num_workers $((SLURM_CPUS_PER_TASK - 1)) \
    --use_thermal_pe --pe_scale 0.1 --use_thermal_subsampling \
    --use_class_balance_loss \
    $FLAGS \
    --save_res \
    --wandb_mode offline
