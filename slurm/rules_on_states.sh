#!/bin/bash
# Final evaluation (10 seeds) of rules of the readout on the states alone, on the reservoirs of their own studies
# (outputs/learning_rules/hpo/<dataset>_db.sqlite3), one condition "<leak> <rule> <model>" per task of a job array (the
# line SLURM_ARRAY_TASK_ID of TASK_FILE), as slurm/jv_references.sh (bachue.performances.partial_order2_evaluation
# studies run <model> 500 10); "merge" instead: the merge of the parts of each rule and leak of RULES into
# outputs/expansions/performances/<dataset>/<dataset>_[leak_]<rule>_readout_rules.csv. From the root of a checkout of
# bachue on PlaFRIM, e.g. for InsectSound:
#   for leak in 0 1; do for rule in lms rls; do for model in mean_hag var_hag random_ee random_ei; do
#       echo "$leak $rule $model"; done; done; done > slurm/tasks/rules_on_states_insect_sound.txt
#   sbatch --constraint=zonda --array=0-15%4 --cpus-per-task=16 --mem=96G --time=1-00:00:00 --job-name=rules-on-states \
#       --output=slurm/logs/%x-%A_%a.out --export=ALL,DATASET=InsectSound,TASK_FILE=slurm/tasks/rules_on_states_insect_sound.txt \
#       slurm/rules_on_states.sh
#   sbatch --dependency=afterany:<array> --constraint=zonda --cpus-per-task=1 --mem=8G --time=01:00:00 \
#       --job-name=rules-on-states-merge --output=slurm/logs/%x-%j.out --export=ALL,DATASET=InsectSound,RULES="lms rls" \
#       slurm/rules_on_states.sh merge
# A variant of the online rules (bachue.settings.RULE_VARIANT): BACHUE_RULE_NORMALIZATION and BACHUE_STUDY_MAX_EPOCHS in
# the environment of sbatch (--export=ALL), for the studies and their evaluations alike.
set -euo pipefail
set +u
module load micromamba
export MAMBA_ROOT_PREFIX=$HOME/micromamba
eval "$(micromamba shell hook -s bash)"
micromamba activate hag_env
set -u
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
CPUS=${SLURM_CPUS_PER_TASK:-1}
export PYTHONPATH=$PWD:${HAG_DIR:-$HOME/hag_core} BACHUE_DATASET=$DATASET BACHUE_TASK=next_phrase BACHUE_WITH_CALLS=1 \
    BACHUE_SEARCH_READOUT=0 BACHUE_ONLINE_MAX_EPOCHS=${BACHUE_ONLINE_MAX_EPOCHS:-${BACHUE_STUDY_MAX_EPOCHS:-3000}} BACHUE_WORKERS=$CPUS BACHUE_RULE_PROCESSES=$CPUS \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMBA_CACHE_DIR=/dev/shm/numba_cache_${SLURM_JOB_ID:-local}_${SLURM_ARRAY_TASK_ID:-0}
trap 'rm -rf "$NUMBA_CACHE_DIR"' EXIT
if [ "${1:-}" = merge ]; then
    read -r -a RULES <<< "${RULES:-lms rls}"
    for leak in 0 1; do for rule in "${RULES[@]}"; do
        BACHUE_LEAKY_RESERVOIRS=$leak BACHUE_STUDY_RULE=$rule python -m bachue.performances.partial_order2_evaluation studies merge | tail -1
    done; done
else
    read -r LEAK RULE MODEL < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$TASK_FILE")
    echo "[slurm] job ${SLURM_JOB_ID} ${SLURM_ARRAY_TASK_ID}: $DATASET, leak $LEAK, $RULE, $MODEL 500, on $(hostname), $CPUS cores"
    BACHUE_LEAKY_RESERVOIRS=$LEAK BACHUE_STUDY_RULE=$RULE python -m bachue.performances.partial_order2_evaluation studies run "$MODEL" 500 10
fi
