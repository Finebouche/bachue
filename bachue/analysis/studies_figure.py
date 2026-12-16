"""
Figure of the studies of the rules on selected products (bachue.hpo.partial_order2_study), on the datasets of
classification (accuracy) and the forecasting tasks (NRMSE, with the references NG-RC and Volterra):
visualisations/résultats/regles_et_selections.html, the best cross-validation accuracy of each study by selection and
by rule, for a dataset, a reservoir, a size and a leak chosen in the page; a study with less than N_TRIALS completed
trials is drawn with a dashed outline. Its two references, for the rules RULES of the page:
  - "linear": the rule on the states alone (the studies "<rule>" of bachue.hpo.learning_rules_study, and for ridge
    those of the readout "last" -> "last" of bachue.hpo.readout_window_study);
  - "order2": the rule on all the monomials of order 2 (the studies "<rule>:2" of learning_rules_study);
  - "volterra": the ridge readout on the Volterra kernel of the MFCC, without reservoir (bachue.hpo.kernel_study, kind
    "expansions"; model "none", size the window of frames: the same point for all the reservoirs and leaks of the page).

The data of the page (its block <script id="data">) are read from the databases of the studies,
outputs/<kind>/hpo/<dataset>_db.sqlite3 (kinds expansions, learning_rules and readout_window, and the former kinds
partial_order2 and kernels of expansions), and from the parts
of the jobs not merged yet (outputs/<kind>/hpo/parts/<dataset>/<study>/<dataset>_db.sqlite3); the copy of a study
with the most completed trials is kept. The test accuracies (the choice "test" of the page) are the final evaluations
of the studies, 10 seeds each, read from the databases outputs/<kind>/performances/<dataset>_db.sqlite3 (read_tests,
bachue.analysis.evaluations): each rule on the reservoirs of its own studies only. From the root of a checkout:
    python -m bachue.analysis.studies_figure            # reads the databases, updates the page
    python -m bachue.analysis.studies_figure json       # prints the data (on PlaFRIM, where the parts are)
    python -m bachue.analysis.studies_figure <file>     # updates the page from these printed data and the databases
"""
import json
import math
import re
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

from bachue.analysis.evaluations import QUERY, databases
from bachue.common import OUTPUTS_DIR
from bachue.hpo.studies import N_TRIALS
from bachue.models.reservoirs import PURE_MODELS
from bachue.settings import FORECASTING_TASKS

# (and the former kinds of expansions, partial_order2 and kernels, read when copied from an older checkout)
KINDS = ("expansions", "learning_rules", "readout_window", "partial_order2", "kernels")
RULES = ("ridge", "nlms", "eh_np_local", "neh", "lms", "rls")  # (the rules of the page, among those of the references;
# lms and rls: on the states alone only)
FIGURE = OUTPUTS_DIR.parent / "visualisations" / "résultats" / "regles_et_selections.html"
# rows of the cross-validation of each dataset (the prediction points of the train songs, the train instances: the standard
# error of an accuracy in the page) and number of outputs (the products of the selection "scores")
ROWS = {"marron1": 10698, "japanese_vowels": 270, "insect_sound": 25000}  # (marron1: one row per prediction point, calls and the point before
# the first phrase included, BACHUE_WITH_CALLS=1)
TEST_ROWS = {"japanese_vowels": 370, "insect_sound": 25000}  # (test instances: the binomial standard error of a test accuracy in the page)
OUTPUTS = {"marron1": 29, "japanese_vowels": 9, "insect_sound": 10}
# "[next_phrase_calls_|<dataset>_][leak_]<rule>-<selection>_<model>_<size>" (bachue.settings.STUDY_PREFIX, rule_tag),
# and the studies on the states alone, "[leak_][<rule>_]<model>_<size>" (without rule: the ridge readout)
MODEL = "|".join(PURE_MODELS)
# the forecasting tasks (bachue.tasks.forecasting), scored by their NRMSE (lower is better; the studies maximize
# -NRMSE): their values in the page are NRMSE, not accuracies in % (DATA.metrics), with 4 significant digits
FORECASTING = {re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower() for name in FORECASTING_TASKS}


def score_of(dataset, value):
    """Value of the page of a study or an evaluation: the accuracy in % (2 decimals), or the NRMSE of a forecasting
    task (value: -NRMSE for a study, NRMSE for an evaluation; 4 significant digits)."""
    if value is None:
        return None
    return float(f"{abs(value):.4g}") if dataset in FORECASTING else round(100 * value, 2)
SELECTED = re.compile(rf"^(?P<leak>leak_)?(?P<rule>[^-]+)-(?P<selection>.+)_(?P<model>{MODEL})_(?P<size>\d+)$")
STATES = re.compile(rf"^(?P<leak>leak_)?(?:(?P<rule>[a-z_]+?)_)?(?P<model>{MODEL})_(?P<size>\d+)$")


def study_of(kind, name):
    """(leak, rule, selection, model, size) of a study of a kind shown in the page, None otherwise."""
    selected, states = SELECTED.match(name), STATES.match(name)
    order = selected and re.fullmatch(r"order\d+", selected["selection"])
    if kind in ("expansions", "learning_rules") and order:  # (all the monomials of an order; learning_rules: former)
        match, rule, selection = selected, selected["rule"], selected["selection"]
    elif kind in ("expansions", "partial_order2") and selected:
        match, rule, selection = selected, selected["rule"], selected["selection"].replace("-", ":")
    elif kind == "learning_rules" and states and states["rule"] in RULES:
        match, rule, selection = states, states["rule"], "linear"
    elif kind == "readout_window" and states and states["rule"] is None:
        match, rule, selection = states, "ridge", "linear"
    elif kind in ("expansions", "kernels") and (kernel := re.fullmatch(r"(?P<kernel>[a-z]+)_(?P<window>\d+)", name)):
        # (a ridge readout on a kernel of the inputs, without reservoir: model "none", size its window of frames)
        return [0, "ridge", kernel["kernel"], "none", int(kernel["window"])]
    else:
        return None
    return [int(bool(match["leak"])), rule, selection, match["model"], int(match["size"])]


def read_studies(known=()):
    """dict(date, n_trials, rows, outputs, studies: [[dataset, leak, rule, selection, model, size, best accuracy,
    completed trials]]) of the databases and of the parts of the kinds KINDS, and of the studies known (read
    elsewhere)."""
    studies = {tuple(study[:6]): study for study in known}
    for kind in KINDS:
        folder = OUTPUTS_DIR / kind / "hpo"
        for database in sorted(folder.glob("*.sqlite3")) + sorted(folder.glob("parts/*/*/*.sqlite3")):
            dataset = database.name.removesuffix("_db.sqlite3")
            connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)  # (read-only: no file created)
            try:
                rows = list(connection.execute(QUERY))
            except sqlite3.DatabaseError as error:  # (e.g. the pointer of a file of Git LFS not downloaded)
                print(f"{database}: not read ({error})", file=sys.stderr)
                continue
            finally:
                connection.close()
            for name, done, best in rows:
                described = study_of(kind, name.removeprefix("next_phrase_calls_").removeprefix(f"{dataset}_"))
                if described is None:
                    continue
                study = [dataset] + described + [score_of(dataset, best), done]
                if done >= studies.get(tuple(study[:6]), study)[7]:
                    studies[tuple(study[:6])] = study
    # the references without reservoir of the forecasting tasks (NG-RC, Volterra: bachue.performances.forecasting_baselines,
    # their hyperparameters chosen on a grid, no Optuna study): their NRMSE of the cross-validation, as a complete study
    for database in databases():
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        rows = connection.execute("""select dataset, selection, size, json_extract(metrics, '$.cv_nrmse') from evaluations
                                     where model = 'none' and json_extract(metrics, '$.cv_nrmse') is not null""").fetchall()
        connection.close()
        for dataset, selection, size, cv_nrmse in rows:
            studies[(dataset, 0, "ridge", selection, "none", size)] = [dataset, 0, "ridge", selection, "none", size,
                                                                       score_of(dataset, cv_nrmse), N_TRIALS]
    return dict(date=datetime.now().strftime("%Y-%m-%d %H:%M"), n_trials=N_TRIALS, rows=ROWS, outputs=OUTPUTS,
                test_rows=TEST_ROWS, metrics={dataset: "nrmse" for dataset in sorted(FORECASTING)},
                studies=sorted(studies.values()))


def read_tests(known=()):
    """[[dataset, leak, rule, selection, model, size, mean test accuracy, seeds, standard deviation over the seeds]]
    of the final evaluations of the studies (accuracies in %; the NRMSE of a forecasting task), and of the tests known (read elsewhere: the one with
    more seeds kept). Read from the databases of the evaluations (bachue.analysis.evaluations): each rule on the
    reservoirs of its own studies (own), the readout "last" -> "last"."""
    tests = {tuple(test[:6]): test for test in known}
    for database in databases():
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        rows = connection.execute("""select dataset, leak, rule, selection, model, size,
                                     group_concat(coalesce(accuracy, json_extract(metrics, '$.nrmse')))
                                     from evaluations where own and readout = 'last'
                                     and coalesce(accuracy, json_extract(metrics, '$.nrmse')) is not null
                                     group by dataset, leak, rule, selection, model, size, study""").fetchall()
        connection.close()
        for *key, accuracies in rows:
            if key[2] not in RULES or (key[4] not in PURE_MODELS and key[4] != "none"):
                continue
            values = [(1 if key[0] in FORECASTING else 100) * float(value) for value in accuracies.split(",")]
            mean = sum(values) / len(values)
            deviation = math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1)) if len(values) > 1 else 0.0
            digits = (lambda x: float(f"{x:.4g}")) if key[0] in FORECASTING else (lambda x: round(x, 2))
            test = key + [digits(mean), len(values), digits(deviation)]
            if test[7] >= tests.get(tuple(key), test)[7]:
                tests[tuple(key)] = test
    return sorted(tests.values())


def write_figure(data):
    """Replaces the data of the page (the block <script id="data" type="application/json">)."""
    page = FIGURE.read_text()
    block = re.compile(r'(<script id="data" type="application/json">).*?(</script>)', re.DOTALL)
    if not block.search(page):
        raise ValueError(f"{FIGURE}: no block <script id=\"data\">")
    text = json.dumps(data, separators=(",", ":")).replace("],[", "],\n[")
    FIGURE.write_text(block.sub(lambda match: f"{match[1]}\n{text}\n{match[2]}", page))
    complete = sum(study[7] >= data["n_trials"] for study in data["studies"])
    print(f"{FIGURE}: {len(data['studies'])} studies, {complete} with {data['n_trials']} completed trials, "
          f"{len(data.get('tests', []))} final evaluations ({data['date']})")


if __name__ == "__main__":
    argument = sys.argv[1] if len(sys.argv) > 1 else ""
    if argument == "json":
        print(json.dumps(read_studies() | dict(tests=read_tests())))
    elif argument:  # (the data printed elsewhere, at their date, completed by the databases of this checkout)
        printed = json.loads(Path(argument).read_text())
        write_figure(read_studies(printed["studies"]) | dict(date=printed["date"],
                                                             tests=read_tests(printed.get("tests", []))))
    else:
        write_figure(read_studies() | dict(tests=read_tests()))
