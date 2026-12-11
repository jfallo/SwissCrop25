#!/usr/bin/bash -l

#SBATCH --job-name=run_encodings
#SBATCH --time=0-04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --array=0-14
#SBATCH --output=logs/%x_%A_%a.out

module load apptainer

cd $HOME/SwissCrop25
export OMP_NUM_THREADS=1

SEEDS=(42 43 44)
CONFIGS=("doy:--use_pe" "cgdd:--use_tpe" "doy_cgdd:--use_pe --use_tpe"
         "cgdd_seasonal:--temp_var cgdd_seasonal --use_tpe"
         "doy_cgdd_seasonal:--temp_var cgdd_seasonal --use_pe --use_tpe")

N_CONFIGS=${#CONFIGS[@]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / N_CONFIGS))]}
IFS=: read -r NAME FLAGS <<< "${CONFIGS[$((SLURM_ARRAY_TASK_ID % N_CONFIGS))]}"

apptainer exec --nv conda.sif python src/train_supervised.py \
    --seed $SEED --res_dir storage/encodings/$NAME/seed$SEED \
    --num_workers $((SLURM_CPUS_PER_TASK - 1)) \
    --use_thermal_subsampling $FLAGS \
    --use_class_balance_loss \
    --wandb_mode offline