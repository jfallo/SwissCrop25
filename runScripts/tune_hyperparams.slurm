#!/usr/bin/bash -l

#SBATCH --job-name=tune_hyperparams
#SBATCH --time=0-02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=1
#SBATCH --array=0-13%4
#SBATCH --output=logs/%x_%A_%a.out

module load apptainer

cd $HOME/SwissCrop25
export OMP_NUM_THREADS=1

SEEDS=(42)

# one factor at a time around the defaults (purity 0, clear frac 0, length 24)
CONFIGS=("default:")
for v in 0.6 0.8 0.9 0.95 0.98; do CONFIGS+=("purity$v:--min_purity $v");    done
for v in 0.5 0.67 0.75 0.8 0.9; do CONFIGS+=("clear$v:--min_clear_frac $v"); done
for v in 18 30 36;              do CONFIGS+=("len$v:--max_seq_len $v");      done

N_CONFIGS=${#CONFIGS[@]}
SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / N_CONFIGS))]}
IFS=: read -r NAME FLAGS <<< "${CONFIGS[$((SLURM_ARRAY_TASK_ID % N_CONFIGS))]}"
echo "config $NAME | seed $SEED | node $(hostname)"

apptainer exec --nv conda.sif python src/train_supervised.py \
    --seed $SEED --res_dir storage/tune/$NAME/seed$SEED \
    --num_workers $((SLURM_CPUS_PER_TASK - 1)) \
    --use_tpe --use_thermal_subsampling \
    $FLAGS \
    --use_class_balance_loss \
    --wandb_mode offline