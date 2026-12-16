"""
Databases of the final evaluations of the studies, one per kind of study and dataset, next to those of the studies
(outputs/<kind>/hpo/<dataset>_db.sqlite3): outputs/<kind>/performances/<dataset>_db.sqlite3, kinds expansions,
learning_rules and readout_window. The evaluation scripts write in them (bachue.performances): each job of an
evaluation writes its part, outputs/<kind>/performances/parts/<dataset>/<results>/<part>.sqlite3 (save_part: the rows as
the script makes them; SQLite supports badly the writes of several jobs in one file on the network file systems), then the
command "merge" of the script stores them in the database of its dataset (merge_parts, store: the rows of the same
evaluation, model and size replaced, the others kept). The parts, as those of the studies, are not tracked by git.
<results>: the name of an evaluation ("next_phrase_calls_leak_nlms-pca-64_readout_rules", "next_phrase_calls_leak_hpo",
"japanese_vowels_volterra_32"), from which its dataset, leak and study are read (described). Tables:
  - evaluations: one row per evaluated reservoir and seed: kind (of its study: expansions, learning_rules or
    readout_window), dataset, leak, rule (the rule, "nlms"), label (the rule and its inputs, "nlms:pca:64", "ridge:2"),
    selection ("linear": the states, "order<n>": all the monomials of an order, "pca:64": selected products, "volterra":
    a kernel of the inputs without reservoir), readout ("last" -> "last", "tail" or the readout of a study of
    readout_window, "tail-mean-5"), model, size (the window of frames of a kernel), seed, study (name of the Optuna study
    whose reservoirs are evaluated, None when it is in no database of outputs/<kind>/hpo), own (1: the rule of the row is
    that of the study, the reservoirs optimized for it; 0: another rule on these reservoirs, not a fair comparison),
    accuracy, f1_macro, cv_accuracy (of the configuration chosen on the train songs or instances), hyperparameters (JSON:
    those chosen for the readout), metrics (JSON: the other metrics), row (JSON: the row as written by the script, read
    back by read_results), results;
  - curves: the cross-validation accuracy of each configuration of the readout tried in an evaluation: kind, dataset,
    leak, label, readout, model, size, study, configuration (JSON), epochs, cv_accuracy, row, results;
  - studies: the studies of the dataset in the databases outputs/<kind>/hpo/<dataset>_db.sqlite3 (and in their parts not
    merged yet): study, completed trials, best cross-validation accuracy (the copy with the most completed trials),
    updated by store and by the command "studies"; the studies without evaluation: those absent from evaluations.
The CSV files of an older checkout (the copies on PlaFRIM, the files written before 2026-12-13) are imported by the
command "import" (a study evaluated several times, in a part and in the merged file: the file with the most rows kept).
Example (the fair comparisons only, own; the Optuna databases can be attached for the trials themselves):
    select label, selection, model, avg(accuracy), count(*), completed from evaluations join studies using (study)
    where own and leak = 0 group by study order by avg(accuracy) desc
From the root of a checkout:
    python -m bachue.analysis.evaluations import [<files>]   # the CSV files (default: all of outputs/<kind>/performances)
    python -m bachue.analysis.evaluations studies            # updates the tables studies
"""
import json
import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

from bachue.common import OUTPUTS_DIR
from bachue.settings import rule_tag

KINDS = ("expansions", "learning_rules", "readout_window")
FORMER_KINDS = {"partial_order2": "expansions", "kernels": "expansions"}  # (files of an older checkout)
KEYS = ("dataset", "condition", "network_size", "seed", "rule", "order", "selection", "points", "decision", "tail",
        "kernel", "window", "n_train", "n_test")
# (columns of the metrics, the others: hyperparameters; nrmse and cv_nrmse: the forecasting tasks, bachue.tasks.forecasting)
METRIC = re.compile(r"^(accuracy|f1_macro|end_recall|nrmse|cv_nrmse)")
# (completed trials and best value of each study of an Optuna database)
QUERY = """select s.study_name, count(v.value), max(v.value) from studies s
           left join trials t on t.study_id = s.study_id and t.state = 'COMPLETE'
           left join trial_values v on v.trial_id = t.trial_id group by s.study_name"""
SCHEMA = """
create table if not exists evaluations (kind text, dataset text, leak integer, rule text, label text, selection text,
    readout text, model text, size integer, seed integer, study text, own integer, accuracy real, f1_macro real,
    cv_accuracy real, hyperparameters text, metrics text, row text, results text);
create table if not exists curves (kind text, dataset text, leak integer, label text, readout text, model text,
    size integer, study text, configuration text, epochs integer, cv_accuracy real, row text, results text);
create table if not exists studies (study text primary key, completed integer, best_cv_accuracy real);
create index if not exists evaluations_results on evaluations (results, model, size);
create index if not exists evaluations_study on evaluations (study);
create index if not exists curves_results on curves (results, model, size);
"""


def selection_of(label):
    """Selection of a rule label: "linear", "order<n>" or the selection of products."""
    inputs = label.partition(":")[2]
    return f"order{inputs}" if inputs.isdigit() else inputs or "linear"


def datasets():
    """Names of the datasets of the databases of the studies (the prefixes of their evaluations)."""
    return sorted({path.name.removesuffix("_db.sqlite3") for path in OUTPUTS_DIR.glob("*/hpo/*_db.sqlite3")})


def described(kind, results, names=None):
    """(dataset, leak, key, study name without model and size, own(label)) of the evaluation results of a kind, None for
    the results of another analysis. key: the tag of its file ("nlms-pca-64", "readout-tail-mean-5", "volterra_32");
    own(label): 1 if label is the rule of the study."""
    kind = FORMER_KINDS.get(kind, kind)
    for prefix, dataset in [("next_phrase_calls_", "marron1")] + [(f"{name}_", name) for name in names or datasets()]:
        if results.startswith(prefix):
            rest = results.removeprefix(prefix)
            break
    else:
        return None
    leak = rest.startswith("leak_")
    rest = rest.removeprefix("leak_")
    head = prefix + "leak_" * leak
    if kind == "expansions" and (kernel := re.fullmatch(r"[a-z]+_\d+", rest)):  # (a kernel, without reservoir)
        return dataset, int(leak), rest, head + kernel[0], lambda label: 1
    if kind in ("expansions", "learning_rules") and (rest == "readout_rules" or rest.endswith("_readout_rules")):
        tag = rest.removesuffix("readout_rules").removesuffix("_")
        if tag in ("", "tail"):  # (all the rules on the reservoirs of a study of the ridge readout: "last" -> "last",
            # or "tail" of BACHUE_SEARCH_READOUT=1)
            return dataset, int(leak), tag, head + tag if tag else head.removesuffix("_"), lambda label: int(label == "ridge")
        # (the rule of a study, on its reservoirs; a variant of an online rule, "nlms-center-e10000": that rule)
        base = re.sub(r"(-(center|none))?(-e\d+)?$", "", tag)
        return dataset, int(leak), tag, head + tag, lambda label: int(rule_tag(label) in (tag, base))
    if kind == "readout_window" and (readout := re.fullmatch(r"(?:readout-(?P<readout>.+)_)?hpo", rest)):
        tag = f"readout-{readout['readout']}" if readout["readout"] else ""
        return dataset, int(leak), tag, head + tag if tag else head.removesuffix("_"), lambda label: 1
    return None


def study_names():
    """{study: (dataset, completed trials, best accuracy)} of the databases of the studies of all the kinds and of their
    parts (the copy with the most completed trials; the evaluations of a kind can read the studies of another, e.g.
    those of "lms" or "ridge:2" in expansions)."""
    names = {}
    for folder in sorted(OUTPUTS_DIR.glob("*/hpo")):
        for database in sorted(folder.glob("*.sqlite3")) + sorted(folder.glob("parts/*/*/*.sqlite3")):
            dataset = database.name.removesuffix("_db.sqlite3")
            connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)  # (read-only: no file created)
            try:
                for name, done, best in connection.execute(QUERY):
                    if done >= names.get(name, (None, -1, None))[1]:
                        names[name] = (dataset, done, best)
            except sqlite3.DatabaseError as error:  # (e.g. the pointer of a file of Git LFS not downloaded)
                print(f"{database}: not read ({error})", file=sys.stderr)
            finally:
                connection.close()
    return names


def records(frame):
    """Rows of a DataFrame as dicts of Python values (the floats unchanged: json writes them without loss), the missing
    values None."""
    if frame is None or frame.empty:
        return []
    return [{key: None if pd.isna(value) else value.item() if hasattr(value, "item") else value
             for key, value in row.items()} for row in frame.to_dict("records")]


def group_of(row):
    """(model, size, label) of a row of results: its reservoir, or "none" and the window of a kernel."""
    if "condition" in row:
        return row["condition"], int(row["network_size"]), row.get("rule") or "ridge"
    return "none", int(row["window"]), "ridge"


def normalized(kind, results, rows, curve_rows, names):
    """(rows of evaluations, rows of curves) of the tables for the rows of results (and of their curves) of an
    evaluation, names: study_names()."""
    dataset, leak, key, head, own = described(kind, results)
    readout = key.removeprefix("readout-") if key.startswith("readout-") else "tail" if key == "tail" else "last"

    def study(model, size):  # (the study of a kernel: its name only, without model and size)
        name = head if model == "none" else f"{head}_{model}_{size}"
        return name if name in names else None
    evaluations = []
    for row in rows:
        model, size, label = group_of(row)
        hyper = {k: v for k, v in row.items() if k not in KEYS and k != "cv_accuracy" and not METRIC.match(k)
                 and v not in (None, "")}
        metrics = {k: v for k, v in row.items() if METRIC.match(k) and k not in ("accuracy", "f1_macro")}
        evaluations.append((kind, dataset, leak, label.partition(":")[0], label,
                            selection_of(label) if model != "none" else key.split("_")[0], readout, model, size,
                            int(row.get("seed") or 0), study(model, size), own(label), row.get("accuracy"),
                            row.get("f1_macro"), row.get("cv_accuracy"), json.dumps(hyper), json.dumps(metrics),
                            json.dumps(row), results))
    groups = {(model, size) for model, size, _ in map(group_of, rows)}
    curves = []
    for row in curve_rows:
        if "condition" not in row or (row["condition"], int(row["network_size"])) not in groups:
            continue
        model, size, label = group_of(row)
        configuration = {k: v for k, v in row.items() if k not in ("condition", "network_size", "rule", "epochs",
                                                                   "cv_accuracy", "cv_nrmse") and v not in (None, "")}
        epochs = row.get("epochs")
        curves.append((kind, dataset, leak, label, readout, model, size, study(model, size), json.dumps(configuration),
                       int(epochs) if epochs not in (None, "") else None, row.get("cv_accuracy"), json.dumps(row),
                       results))
    return evaluations, curves


def database_of(kind, dataset):
    """Database of the evaluations of a kind of study and of a dataset (a former kind: that of expansions)."""
    return OUTPUTS_DIR / FORMER_KINDS.get(kind, kind) / "performances" / f"{dataset}_db.sqlite3"


def databases():
    """Databases of the evaluations of all the kinds and datasets."""
    return sorted(OUTPUTS_DIR.glob("*/performances/*_db.sqlite3"))


def connect(kind, dataset):
    """Connection to the database of a kind and of a dataset (created with its tables if missing)."""
    database_of(kind, dataset).parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(database_of(kind, dataset))
    connection.executescript(SCHEMA)
    return connection


def store(kind, results, frame, curves=None, names=None):
    """Stores the rows of an evaluation results of a kind (frame: one row per reservoir and seed, as written by its
    script; curves: those of its cross-validation) in the database of its kind and dataset: the rows of the same
    evaluation, model and size replaced. Returns the number of rows stored."""
    kind = FORMER_KINDS.get(kind, kind)
    if described(kind, results) is None:
        raise ValueError(f"{results}: not the name of a final evaluation of {kind}")
    names = study_names() if names is None else names
    evaluations, curve_rows = normalized(kind, results, records(frame), records(curves), names)
    dataset = evaluations[0][1] if evaluations else None
    if dataset is None:
        return 0
    connection = connect(kind, dataset)
    with connection:
        for model, size in {(row[7], row[8]) for row in evaluations}:
            for table in ("evaluations", "curves"):
                connection.execute(f"delete from {table} where results = ? and model = ? and size = ?",
                                   (results, model, size))
        connection.executemany(f"insert into evaluations values ({','.join('?' * 19)})", evaluations)
        connection.executemany(f"insert into curves values ({','.join('?' * 13)})", curve_rows)
        connection.executemany("insert or replace into studies values (?, ?, ?)",
                               [(name, *names[name][1:]) for name in {row[10] for row in evaluations} if name])
    connection.close()
    return len(evaluations)


def part_folder(kind, results):
    """Folder of the parts of an evaluation results: outputs/<kind>/performances/parts/<dataset>/<results>."""
    dataset = described(kind, results)[0]
    return database_of(kind, dataset).parent / "parts" / dataset / results


def save_part(kind, results, part, frame, curves=None):
    """Writes the part (a job: "<condition>_<size>") of an evaluation results: its rows and those of its curves."""
    path = part_folder(kind, results) / f"{part}.sqlite3"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    connection = sqlite3.connect(path)
    frame.to_sql("results", connection, index=False)
    if curves is not None and not curves.empty:
        curves.to_sql("curves", connection, index=False)
    connection.close()
    return path


def merge_parts(kind, results):
    """Stores the parts of an evaluation results in the database of its dataset (store); returns (the rows of all its
    parts, those of their curves) as written by the script."""
    frames, curves = [], []
    for path in sorted(part_folder(kind, results).glob("*.sqlite3")):
        connection = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        tables = {name for name, in connection.execute("select name from sqlite_master where type = 'table'")}
        frames.append(pd.read_sql("select * from results", connection))
        if "curves" in tables:
            curves.append(pd.read_sql("select * from curves", connection))
        connection.close()
    if not frames:
        raise FileNotFoundError(f"no part in {part_folder(kind, results)}")
    frame = pd.concat(frames, ignore_index=True)
    curve_frame = pd.concat(curves, ignore_index=True) if curves else pd.DataFrame()
    print(f"{results}: {len(frames)} parts, {store(kind, results, frame, curve_frame)} rows stored")
    return frame, curve_frame


def read_results(kind, results, curves=False):
    """Rows of an evaluation results of a kind (or of its curves) as written by its script, from the database of its
    kind and dataset."""
    if (description := described(kind, results)) is None:
        raise ValueError(f"{results}: not the name of a final evaluation of {kind}")
    connection = connect(kind, description[0])
    rows = connection.execute(f"select row from {'curves' if curves else 'evaluations'} where results = ? order by rowid",
                              (results,)).fetchall()
    connection.close()
    return pd.DataFrame([json.loads(row) for row, in rows])


# ---- The interface of the evaluation scripts: a final evaluation (described) in the database, the results of another
# analysis (orders, other readouts, ...) in CSV files of csv_folder as before (<results>.csv, <results>_cv.csv, the parts
# in <results>_parts)
def write(kind, results, frame, curves=None, csv_folder=None):
    """Stores the rows of an evaluation results (and of its curves): in the database for a final evaluation, else in
    the CSV files of csv_folder."""
    if described(kind, results) is not None:
        print(f"{results}: {store(kind, results, frame, curves)} rows stored in {database_of(kind, described(kind, results)[0])}")
        return
    Path(csv_folder).mkdir(parents=True, exist_ok=True)
    frame.to_csv(Path(csv_folder) / f"{results}.csv", index=False)
    if curves is not None and not curves.empty:
        curves.to_csv(Path(csv_folder) / f"{results}_cv.csv", index=False)
    print(f"{results}: saved to {Path(csv_folder) / f'{results}.csv'}")


def write_part(kind, results, part, frame, curves=None, csv_folder=None):
    """Writes the part (a job, "<condition>_<size>") of an evaluation results: save_part for a final evaluation, else
    the CSV files <part>.csv and <part>_cv.csv of csv_folder/<results>_parts."""
    if described(kind, results) is not None:
        return save_part(kind, results, part, frame, curves)
    parts = Path(csv_folder) / f"{results}_parts"
    parts.mkdir(parents=True, exist_ok=True)
    frame.to_csv(parts / f"{part}.csv", index=False)
    if curves is not None and not curves.empty:
        curves.to_csv(parts / f"{part}_cv.csv", index=False)
    return parts / f"{part}.csv"


def merge(kind, results, csv_folder=None):
    """Merges the parts of an evaluation results (merge_parts for a final evaluation, else the CSV files of the parts
    into <results>.csv and <results>_cv.csv); returns (its rows, those of its curves)."""
    if described(kind, results) is not None:
        return merge_parts(kind, results)
    parts = Path(csv_folder) / f"{results}_parts"
    files = sorted(part for part in parts.glob("*.csv") if not part.stem.endswith("_cv"))
    curve_files = sorted(parts.glob("*_cv.csv"))
    print(f"{results}: {len(files)} parts")
    frame = pd.concat([pd.read_csv(part) for part in files], ignore_index=True)
    curves = pd.concat([pd.read_csv(part) for part in curve_files], ignore_index=True) if curve_files else None
    write(kind, results, frame, curves, csv_folder)
    return frame, curves


def read(kind, results, csv_folder=None):
    """Rows of an evaluation results as written by its script: from the database for a final evaluation, else from
    csv_folder/<results>.csv."""
    if described(kind, results) is not None:
        return read_results(kind, results)
    return pd.read_csv(Path(csv_folder) / f"{results}.csv")


def results_of(path):
    """Name of the evaluation of a CSV file of results (that of the folder of a part)."""
    stem = path.parent.name.removesuffix("_parts") if path.parent.name.endswith("_parts") else path.stem
    return stem.removesuffix("_cv")


def import_files(paths=None):
    """Imports CSV files of final evaluations (default: all those of outputs/<kind>/performances, the merged files and
    the parts; for each evaluation, model and size, the file with the most rows); returns ({(kind, dataset): rows stored},
    files of other analyses not read)."""
    if paths is None:
        paths = []
        for performances in sorted(OUTPUTS_DIR.glob("*/performances")):
            paths += sorted(performances.glob("*.csv")) + sorted(performances.glob("*/*.csv"))
            paths += sorted(performances.glob("*/*_parts/*.csv")) + sorted(performances.glob("*_parts/*.csv"))
    names, known = study_names(), datasets()
    chosen, skipped = {}, []  # (kind, results, model, size) -> (rows, curve rows)
    for path in map(Path, paths):
        if path.stem.endswith("_cv"):
            continue
        # (the kind: the folder above "performances", in outputs/ or in a copy brought back from PlaFRIM)
        kind = path.parts[path.parts.index("performances") - 1] if "performances" in path.parts else ""
        kind = FORMER_KINDS.get(kind, kind)
        results = results_of(path)
        if kind not in KINDS or described(kind, results, known) is None:
            skipped.append(str(path))
            continue
        rows = records(pd.read_csv(path))
        cv = path.with_name(path.stem + "_cv.csv")
        curve_rows = records(pd.read_csv(cv)) if cv.exists() else []
        groups = {}
        for row in rows:
            groups.setdefault(group_of(row)[:2], []).append(row)
        for (model, size), group in groups.items():
            if len(group) > len(chosen.get((kind, results, model, size), ([], []))[0]):
                chosen[(kind, results, model, size)] = (group, curve_rows)
    stored = {}
    for (kind, results, _, _), (rows, curve_rows) in chosen.items():
        key = (kind, described(kind, results, known)[0])
        stored[key] = stored.get(key, 0) + store(kind, results, pd.DataFrame(rows), pd.DataFrame(curve_rows), names)
    return stored, skipped


def update_studies():
    """Replaces the table studies of each database by the studies of its dataset in the databases outputs/<kind>/hpo
    (of all the kinds: an evaluation of a kind can read the studies of another)."""
    names = study_names()
    for database in databases():
        dataset = database.name.removesuffix("_db.sqlite3")
        connection = connect(database.parent.parent.name, dataset)
        with connection:
            connection.execute("delete from studies")
            connection.executemany("insert into studies values (?, ?, ?)",
                                   [(name, done, best) for name, (of, done, best) in sorted(names.items()) if of == dataset])
        connection.close()
        print(f"{database.relative_to(OUTPUTS_DIR.parent)}: {sum(of == dataset for of, _, _ in names.values())} studies")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "import":
        stored, skipped = import_files(sys.argv[2:] or None)
        for (kind, dataset), n_rows in sorted(stored.items()):
            print(f"{database_of(kind, dataset).relative_to(OUTPUTS_DIR.parent)}: {n_rows} rows of evaluations stored")
        print(f"{len(skipped)} files of other analyses not read:", *skipped, sep="\n  ")
    elif command == "studies":
        update_studies()
    else:
        raise SystemExit("usage: python -m bachue.analysis.evaluations import [<files>] | studies")
