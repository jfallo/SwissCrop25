#!/usr/bin/bash -l

#SBATCH --job-name=print_patch_norm
#SBATCH --time=0-01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --array=0-1
#SBATCH --output=logs/%x_%A_%a.out

module load apptainer

cd $HOME/SwissCrop25
export OMP_NUM_THREADS=1

SEEDS=(42)
CONFIGS=("tsvit:--use_pe" "tpe:--use_tpe")

N_CONFIGS=${#CONFIGS[@]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / N_CONFIGS))]}
IFS=: read -r NAME FLAGS <<< "${CONFIGS[$((SLURM_ARRAY_TASK_ID % N_CONFIGS))]}"

RUN="apptainer exec --nv conda.sif python src/train_supervised.py --seed $SEED \
     --num_workers $((SLURM_CPUS_PER_TASK - 1)) --use_class_balance_loss --wandb_mode disabled"

echo "=== INIT, raw inputs ($NAME) ==="
$RUN --res_dir storage/tmp/${NAME}_raw/seed$SEED $FLAGS

echo "=== INIT, z-scored inputs ($NAME) ==="
$RUN --res_dir storage/tmp/$NAME/seed$SEED $FLAGS --normalize_doy --normalize_cgdd

echo "=== TRAINED, raw baseline ($NAME) ==="
$RUN --eval_only --res_dir storage/baseline_raw/$NAME/seed$SEED $FLAGS

echo "=== TRAINED, z-scored baseline ($NAME) ==="
$RUN --eval_only --res_dir storage/baseline/$NAME/seed$SEED $FLAGS --normalize_doy --normalize_cgdd