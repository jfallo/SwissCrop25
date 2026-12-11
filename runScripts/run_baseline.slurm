#!/usr/bin/bash -l

#SBATCH --job-name=run_baseline
#SBATCH --time=0-02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --array=0-11
#SBATCH --output=logs/%x_%A_%a.out

module load apptainer

cd $HOME/SwissCrop25
export OMP_NUM_THREADS=1

SEEDS=(42 43 44)
CONFIGS=("tsvit:--use_pe" "t3s:--use_pe --use_thermal_subsampling" "tpe:--use_tpe"
         "t3s_tpe:--use_tpe --use_thermal_subsampling")

N_CONFIGS=${#CONFIGS[@]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / N_CONFIGS))]}
IFS=: read -r NAME FLAGS <<< "${CONFIGS[$((SLURM_ARRAY_TASK_ID % N_CONFIGS))]}"

apptainer exec --nv conda.sif python src/train_supervised.py \
    --seed $SEED --res_dir storage/baseline/$NAME/seed$SEED \
    --num_workers $((SLURM_CPUS_PER_TASK - 1)) \
    $FLAGS \
    --use_class_balance_loss \
    --wandb_mode offline