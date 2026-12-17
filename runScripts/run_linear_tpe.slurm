#!/usr/bin/bash -l

#SBATCH --job-name=run_linear_tpe
#SBATCH --time=0-08:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --array=0-11
#SBATCH --output=logs/%x/%A_%a.out

module load apptainer

cd $HOME/SwissCrop25
export OMP_NUM_THREADS=1

SEEDS=(42 43 44)
CONFIGS=("doy:--use_time_pe --normalize_doy" 
         "doy_t3s:--use_time_pe --normalize_doy --use_thermal_subsampling" 
         "cgdd:--use_thermal_pe --normalize_cgdd" 
         "cgdd_t3s:--use_thermal_pe --normalize_cgdd --use_thermal_subsampling")

N_CONFIGS=${#CONFIGS[@]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / N_CONFIGS))]}
IFS=: read -r NAME FLAGS <<< "${CONFIGS[$((SLURM_ARRAY_TASK_ID % N_CONFIGS))]}"

apptainer exec --nv conda.sif python src/train_supervised.py \
    --seed $SEED --res_dir storage/linear_tpe/$NAME/seed$SEED \
    --num_workers $((SLURM_CPUS_PER_TASK - 1)) \
    $FLAGS \
    --use_class_balance_loss \
    --wandb_mode offline
