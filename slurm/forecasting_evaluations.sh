#!/bin/bash
# Final evaluation (10 seeds) of the studies on the forecasting tasks (bachue.performances.forecasting_evaluation), one
# condition "<leak> <rule> <model>" per task of a job array (the line SLURM_ARRAY_TASK_ID of TASK_FILE), on the
# reservoirs of 500 neurons of its study; "merge": the merge of the parts of each rule of RULES and leak; "baselines": the
# references without reservoir, NG-RC and the Volterra kernel (bachue.performances.forecasting_baselines). From the root
# of a checkout of bachue on PlaFRIM, after the studies and their merge (slurm/submit_hpo_rules.sh), e.g.:
#   for leak in 0 1; do for rule in ridge lms nlms rls; do for model in mean_hag var_hag random_ee random_ei; do
#       echo "$leak $rule $model"; done; done; done > slurm/tasks/forecasting_NARMA10.txt
#   sbatch --constraint=zonda --array=0-31%8 --cpus-per-task=16 --mem=64G --time=1-00:00:00 --job-name=forecasting-evals \
#       --output=slurm/logs/%x-%A_%a.out --export=ALL,DATASET=NARMA10,TASK_FILE=slurm/tasks/forecasting_NARMA10.txt \
#       slurm/forecasting_evaluations.sh
#   sbatch --dependency=afterany:<array> ... --export=ALL,DATASET=NARMA10,RULES="ridge lms nlms rls" slurm/forecasting_evaluations.sh merge
#   sbatch ... --export=ALL,DATASET=NARMA10 slurm/forecasting_evaluations.sh baselines
set -euo pipefail
set +u
module load micromamba
export MAMBA_ROOT_PREFIX=$HOME/micromamba
eval "$(micromamba shell hook -s bash)"
micromamba activate hag_env
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
CPUS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONPATH=$PWD:${HAG_DIR:-$HOME/hag_core} BACHUE_DATASET=$DATASET BACHUE_RULE_PROCESSES=$CPUS \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMBA_CACHE_DIR=/dev/shm/numba_cache_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}
trap 'rm -rf "$NUMBA_CACHE_DIR"' EXIT
if [ "${1:-}" = merge ]; then
    read -r -a RULES <<< "${RULES:-ridge lms nlms rls}"
    for leak in 0 1; do for rule in "${RULES[@]}"; do
        BACHUE_LEAKY_RESERVOIRS=$leak BACHUE_STUDY_RULE=$rule python -m bachue.performances.forecasting_evaluation merge | tail -6
    done; done
elif [ "${1:-}" = baselines ]; then
    export OMP_NUM_THREADS=$CPUS OPENBLAS_NUM_THREADS=$CPUS MKL_NUM_THREADS=$CPUS
    python -m bachue.performances.forecasting_baselines ngrc
    python -m bachue.performances.forecasting_baselines volterra
else
    read -r LEAK RULE MODEL < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASK_FILE")
    echo "[slurm] job ${SLURM_JOB_ID} ${SLURM_ARRAY_TASK_ID}: $DATASET, leak $LEAK, $RULE, $MODEL 500, on $(hostname), $CPUS cores"
    BACHUE_LEAKY_RESERVOIRS=$LEAK BACHUE_STUDY_RULE=$RULE python -m bachue.performances.forecasting_evaluation run "$MODEL" 500 10
fi
