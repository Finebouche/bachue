"""
Final evaluation of the studies on the forecasting tasks (BACHUE_DATASET one of bachue.settings.FORECASTING_TASKS,
bachue.tasks.forecasting): the studies of the rule BACHUE_STUDY_RULE (on the states, on all the monomials of an order,
"ridge:2", or on selected products, "nlms:pca:64"; bachue.hpo.learning_rules_study and partial_order2_study), with its
variant (bachue.settings.RULE_VARIANT). For each condition (a pure model and a size with a study), the hyperparameters
of the readout are chosen again by the cross-validation of the studies (choose_on_series, with the rate, noise and
alpha of the best trial), then for each seed the reservoirs are drawn with the seed (their HAG learning on the first
chunks of the scored train steps), run over the whole series from a zero state (train then test), and the readout is
trained on the scored train steps and scored on the test steps (NRMSE, bachue.tasks.forecasting.nrmse).

Results <prefix>readout_rules (e.g. narma10_leak_nlms_readout_rules: one row per condition, size and seed, with the
NRMSE of the cross-validation, cv_nrmse; and the curves, the -NRMSE of each configuration in the cross-validation) in
the database of the evaluations of the dataset, outputs/<study>/performances/<dataset>_db.sqlite3
(bachue.analysis.evaluations; each job writes its part, merged by the command merge).
Usage (BACHUE_DATASET=<task> BACHUE_STUDY_RULE=<rule> [BACHUE_LEAKY_RESERVOIRS=1], with the variables of the studies):
  python -m bachue.performances.forecasting_evaluation run <model> <size> [nb_seeds]   (results in a part)
  python -m bachue.performances.forecasting_evaluation merge
  python -m bachue.performances.forecasting_evaluation list <sizes>    ("<model> <size>" of the conditions with a study)
"""
import sys

import numpy as np
import pandas as pd

from bachue.analysis import evaluations
from bachue.common import OUTPUTS_DIR
from bachue.hpo.learning_rules_study import MAX_EPOCHS, choose_on_series
from bachue.hpo.studies import best_trial, study_name_of
from bachue.models.readout_rules.training import normalized, rule_inputs, selected_rows, trained
from bachue.models.reservoirs import PURE_MODELS, build, states
from bachue.settings import DATASET, DATASET_NAME, HPO_RULE, STUDY_KIND, STUDY_PREFIX, TASK
from bachue.tasks.forecasting import TEST, TRAIN, WASHOUT, chunks, nrmse, pretrain_of, rows_of, task_data

RESULTS = f"{STUDY_PREFIX}readout_rules"
OUTPUTS = OUTPUTS_DIR / STUDY_KIND / "performances" / DATASET_NAME  # (the CSV of other results, none here)


def run(model, size, nb_seeds):
    """(rows of the results of the condition for each seed, curves of its cross-validation)."""
    trial = best_trial(study_name_of(model, size))
    if trial is None:
        raise ValueError(f"No study {study_name_of(model, size)}")
    params = trial.params
    data = task_data()
    rule, order, selection = rule_inputs(HPO_RULE)
    chosen, curves = choose_on_series(model, params, size, data, [HPO_RULE], params.get("readout:rate"), MAX_EPOCHS,
                                      params.get("readout:noise"), params.get("readout:alpha"))
    hyper, cv_score = chosen[HPO_RULE]
    print(f"{model} ({size}): {HPO_RULE} {hyper}, cross-validation NRMSE {-cv_score:.4f}", flush=True)
    config = {key: value for key, value in hyper.items() if key != "epochs"}
    fitted = chunks(WASHOUT, TRAIN)
    rows = []
    for seed in range(nb_seeds):
        np.random.seed(seed)
        reservoirs = build(model, params, size, pretrain_of(data, fitted))
        all_states = states(reservoirs, [data["inputs"]])[0]
        train_rows, train_states = rows_of(all_states, data, fitted)
        test_rows, test_states = rows_of(all_states, data, [(TRAIN, TRAIN + TEST)])
        fit = [a for a, _ in fitted]
        if selection:
            readout_rows, inputs = selected_rows(selection, train_rows, fit, None, seed)
            X_test = inputs(test_states[TRAIN])
        else:
            readout_rows, normalized_states = normalized(config, train_rows, {**train_states, **test_states}, fit)
            X_test = normalized_states[TRAIN]
        epochs = [hyper["epochs"]] if hyper["epochs"] is not None else [None]
        _, node = next(trained(rule, config, readout_rows, fit, np.random.default_rng([seed, 1]), epochs, order,
                               bool(selection)))
        with np.errstate(all="ignore"):
            score = nrmse(node.run(X_test), test_rows[TRAIN][1])
        rows.append(dict(dataset=DATASET, condition=model, network_size=size, seed=seed, rule=HPO_RULE, order=order,
                         selection=selection or "", **hyper, cv_nrmse=-cv_score, nrmse=score))
        print(f"  seed {seed}: NRMSE {score:.4f}", flush=True)
    return pd.DataFrame(rows), curves.assign(condition=model, network_size=size)


if __name__ == "__main__":
    if TASK != "forecasting" or not HPO_RULE:
        raise ValueError("BACHUE_DATASET: a forecasting task (bachue.settings.FORECASTING_TASKS), BACHUE_STUDY_RULE: a rule")
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "list":
        for size in [int(s) for s in sys.argv[2].split(",")]:
            for model in PURE_MODELS:
                if best_trial(study_name_of(model, size)) is not None:
                    print(model, size)
    elif command == "run":
        model, size = sys.argv[2], int(sys.argv[3])
        results, curves = run(model, size, int(sys.argv[4]) if len(sys.argv) > 4 else 10)
        evaluations.write_part(STUDY_KIND, RESULTS, f"{model}_{size}", results, curves, OUTPUTS)
    elif command == "merge":
        results, _ = evaluations.merge(STUDY_KIND, RESULTS, OUTPUTS)
        print(results.groupby("condition").nrmse.agg(["mean", "std", "count"]).round(4).to_string())
    else:
        raise ValueError(f"Unknown command {command!r}: run, merge or list")
