import json
import sqlite3

import pandas as pd
import pytest

import bachue.analysis.evaluations as evaluations

STUDY = "next_phrase_calls_nlms-pca-64_mean_hag_500"
RESULTS = "next_phrase_calls_nlms-pca-64_readout_rules"


def frame(accuracies, model="mean_hag"):
    """Rows of an evaluation as written by its script, one per seed."""
    return pd.DataFrame([dict(condition=model, network_size=500, seed=seed, rule="nlms:pca:64", order=1, selection="pca:64",
                              points="last", decision="last", tail=None, rate=0.1, epochs=30, cv_accuracy=0.85,
                              accuracy=accuracy, f1_macro=0.8) for seed, accuracy in enumerate(accuracies)])


CURVES = pd.DataFrame([dict(rule="nlms:pca:64", rate=0.1, epochs=30, cv_accuracy=0.85, condition="mean_hag",
                            network_size=500)])


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    # an empty outputs/ with the study of the evaluation in its databases
    monkeypatch.setattr(evaluations, "OUTPUTS_DIR", tmp_path)
    monkeypatch.setattr(evaluations, "datasets", lambda: ["japanese_vowels"])
    monkeypatch.setattr(evaluations, "study_names", lambda: {STUDY: ("marron1", 400, 0.86)})
    return tmp_path


def test_described():
    # the dataset, the leak, the key of the evaluation and the study of its reservoirs; own: the rule of the study only
    names = ["japanese_vowels"]
    dataset, leak, key, study, own = evaluations.described("expansions", "next_phrase_calls_leak_nlms-pca-64_readout_rules",
                                                           names)
    assert (dataset, leak, key, study) == ("marron1", 1, "nlms-pca-64", "next_phrase_calls_leak_nlms-pca-64")
    assert own("nlms:pca:64") == 1 and own("ridge") == 0
    order2 = evaluations.described("expansions", "japanese_vowels_ridge-order2_readout_rules", names)
    assert order2[:4] == ("japanese_vowels", 0, "ridge-order2", "japanese_vowels_ridge-order2") and order2[4]("ridge:2")
    untagged = evaluations.described("learning_rules", "next_phrase_calls_readout_rules", names)
    assert untagged[3] == "next_phrase_calls" and untagged[4]("ridge") == 1 and untagged[4]("nlms") == 0
    tail = evaluations.described("learning_rules", "next_phrase_calls_leak_tail_readout_rules", names)
    assert tail[2:4] == ("tail", "next_phrase_calls_leak_tail") and tail[4]("lms") == 0
    window = evaluations.described("readout_window", "next_phrase_calls_leak_readout-tail-mean-5_hpo", names)
    assert window[2:4] == ("readout-tail-mean-5", "next_phrase_calls_leak_readout-tail-mean-5")
    assert evaluations.described("kernels", "japanese_vowels_volterra_32", names)[2] == "volterra_32"
    assert evaluations.described("readout_window", "next_phrase_calls_hpo_readouts", names) is None
    assert evaluations.described("learning_rules", "next_phrase_calls_readout_rules_orders", names) is None
    assert evaluations.selection_of("nlms:2") == "order2" and evaluations.selection_of("neh") == "linear"


def test_parts_merged_and_replaced(outputs):
    # the parts of the jobs stored in the database of the dataset, the rows read back as written; a new evaluation of
    # the same model and size replaces its rows, those of another model stay
    evaluations.write_part("expansions", RESULTS, "mean_hag_500", frame([0.86, 0.84]), CURVES)
    evaluations.write_part("expansions", RESULTS, "var_hag_500", frame([0.8], "var_hag"))
    merged, curves = evaluations.merge("expansions", RESULTS)
    assert len(merged) == 3 and len(curves) == 1
    connection = sqlite3.connect(outputs / "expansions" / "performances" / "marron1_db.sqlite3")
    rows = connection.execute("select model, seed, accuracy, study, own, selection, hyperparameters, kind from evaluations "
                              "order by model, seed").fetchall()
    assert [row[:3] for row in rows] == [("mean_hag", 0, 0.86), ("mean_hag", 1, 0.84), ("var_hag", 0, 0.8)]
    assert rows[0][3:6] == (STUDY, 1, "pca:64") and rows[2][3] is None and rows[0][7] == "expansions"
    assert json.loads(rows[0][6]) == {"rate": 0.1, "epochs": 30}
    assert connection.execute("select model, cv_accuracy from curves").fetchall() == [("mean_hag", 0.85)]
    assert connection.execute("select * from studies").fetchall() == [(STUDY, 400, 0.86)]
    connection.close()
    read = evaluations.read_results("expansions", RESULTS)
    assert list(read.accuracy) == [0.86, 0.84, 0.8] and set(frame([0]).columns) <= set(read.columns)
    evaluations.write("expansions", RESULTS, frame([0.9]))
    read = evaluations.read_results("expansions", RESULTS)
    assert sorted(zip(read.condition, read.accuracy)) == [("mean_hag", 0.9), ("var_hag", 0.8)]


def test_other_analyses_in_csv(outputs):
    # the results of another analysis (a suffix): CSV files, as before
    folder = outputs / "learning_rules" / "performances" / "marron1"
    name = "next_phrase_calls_readout_rules_orders"
    evaluations.write_part("learning_rules", name, "mean_hag_500", frame([0.7]), CURVES, folder)
    merged, _ = evaluations.merge("learning_rules", name, folder)
    assert (folder / f"{name}.csv").exists() and (folder / f"{name}_cv.csv").exists() and len(merged) == 1
    assert list(evaluations.read("learning_rules", name, folder).accuracy) == [0.7]
    assert evaluations.databases() == []


def test_import_files(outputs):
    # the merged file kept over a part with fewer rows, the curves of its model and size only
    folder = outputs / "expansions" / "performances" / "marron1"
    (folder / f"{RESULTS}_parts").mkdir(parents=True)
    frame([0.86, 0.84]).to_csv(folder / f"{RESULTS}.csv", index=False)
    frame([0.5]).to_csv(folder / f"{RESULTS}_parts" / "mean_hag_500.csv", index=False)
    pd.concat([CURVES, CURVES.assign(condition="var_hag", cv_accuracy=0.7)]).to_csv(folder / f"{RESULTS}_cv.csv",
                                                                                     index=False)
    stored, skipped = evaluations.import_files()
    assert stored == {("expansions", "marron1"): 2} and skipped == []
    connection = sqlite3.connect(outputs / "expansions" / "performances" / "marron1_db.sqlite3")
    assert connection.execute("select seed, accuracy from evaluations order by seed").fetchall() == [(0, 0.86), (1, 0.84)]
    assert connection.execute("select model, cv_accuracy from curves").fetchall() == [("mean_hag", 0.85)]
