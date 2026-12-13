#!/bin/bash
# Final evaluations, on this computer, of the studies of the readouts on selected products of marron1
# (bachue.performances.partial_order2_evaluation studies: the reservoirs of each study, 10 seeds), for the rules RULES
# and the selections SELECTIONS, without and with leak: 4 pure reservoirs of 500 neurons each, JOBS at once, then the
# merge of each rule, selection and leak. Results: next_phrase_calls_[leak_]<rule>-<selection>_readout_rules in
# outputs/expansions/performances/marron1_db.sqlite3 (bachue.analysis.evaluations). A condition with a part is not run again.
#   [RULES="ridge"] [SELECTIONS="pca:64 scores ..."] [JOBS=2] bash slurm/local_selection_evaluations.sh
set -euo pipefail
cd "$(dirname "$0")/.."
read -r -a RULES <<< "${RULES:-ridge}"
read -r -a SELECTIONS <<< "${SELECTIONS:-half_squares leverage:2080 maclaurin:2080 neighbors_t2 neighbors_t3 nystrom:2080 ofr:2080 pca:64 pca_frames:64 r2sp:2080 random:64 random_pairs:2080 residual:2080 scores squares weights_high:64 weights_low:64}"
JOBS=${JOBS:-2}
export PYTHON=${PYTHON:-$HOME/.local/share/micromamba/envs/hag_env/bin/python}
export PYTHONPATH=$PWD:${HAG_DIR:-$HOME/Code/Finebouche/hag} BACHUE_TASK=next_phrase BACHUE_WITH_CALLS=1 BACHUE_SEARCH_READOUT=0
mkdir -p slurm/logs
for rule in "${RULES[@]}"; do for selection in "${SELECTIONS[@]}"; do for leak in 0 1; do
    for model in mean_hag var_hag random_ee random_ei; do echo "$rule:$selection $leak $model"; done
done; done; done | xargs -P "$JOBS" -L 1 bash -c '
    prefix=next_phrase_calls_$([ "$1" = 1 ] && echo leak_)$(echo "$0" | tr : -)
    [ -f "outputs/expansions/performances/parts/marron1/${prefix}_readout_rules/$2_500.sqlite3" ] && exit 0
    BACHUE_STUDY_RULE=$0 BACHUE_LEAKY_RESERVOIRS=$1 "$PYTHON" -m bachue.performances.partial_order2_evaluation \
        studies run "$2" 500 10 > "slurm/logs/local-${prefix}-$2.out" 2>&1 && echo "done $0 leak=$1 $2" || echo "FAILED $0 leak=$1 $2"'
for rule in "${RULES[@]}"; do for selection in "${SELECTIONS[@]}"; do for leak in 0 1; do
    BACHUE_STUDY_RULE=$rule:$selection BACHUE_LEAKY_RESERVOIRS=$leak "$PYTHON" -m bachue.performances.partial_order2_evaluation studies merge
done; done; done
