"""
Page of the ablation of the online rules LMS and NLMS (article 3): visualisations/résultats/ablation_lms_nlms.html,
the variants of their studies (bachue.settings.RULE_VARIANT), each with its own studies (reservoirs optimized for it):
  - "standard": the states standardized (centered and scaled with the train rows), at most 3 000 epochs;
  - "center": the states centered only (BACHUE_RULE_NORMALIZATION=center): the role of the scaling;
  - "e10000": the states standardized, at most 10 000 epochs (BACHUE_STUDY_MAX_EPOCHS=10000): the role of the budget.
For each dataset, rule, leak, variant and pure model of 500 neurons: the best cross-validation accuracy of its study
(outputs/learning_rules/hpo/<dataset>_db.sqlite3), its completed trials, and the test accuracy of its final
evaluation (mean and standard deviation over the seeds, and the number of epochs chosen; the databases of the
evaluations, bachue.analysis.evaluations). From the root of a checkout:
    python -m bachue.analysis.ablation_page
"""
import json
import re
import sqlite3
from datetime import datetime

from bachue.analysis.evaluations import QUERY, databases
from bachue.common import OUTPUTS_DIR
from bachue.hpo.studies import N_TRIALS

PAGE = OUTPUTS_DIR.parent / "visualisations" / "résultats" / "ablation_lms_nlms.html"
DATASETS = {"marron1": "next_phrase_calls_", "japanese_vowels": "japanese_vowels_", "insect_sound": "insect_sound_"}
RULES = ("lms", "nlms")
VARIANTS = {"standard": "", "center": "-center", "e10000": "-e10000"}
MODELS = ("mean_hag", "var_hag", "random_ee", "random_ei")
SIZE = 500
NAME = re.compile(rf"^(?P<leak>leak_)?(?P<rule>{'|'.join(RULES)})(?P<variant>-center|-e10000)?_(?P<model>{'|'.join(MODELS)})_{SIZE}$")

if __name__ == "__main__":
    studies, tests = {}, {}
    for dataset, prefix in DATASETS.items():
        database = OUTPUTS_DIR / "learning_rules" / "hpo" / f"{dataset}_db.sqlite3"
        if not database.exists():
            continue
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        for name, done, best in connection.execute(QUERY):
            match = NAME.match(name.removeprefix(prefix))
            if match and name.startswith(prefix):
                variant = {None: "standard", "-center": "center", "-e10000": "e10000"}[match["variant"]]
                key = (dataset, match["rule"], int(bool(match["leak"])), variant, match["model"])
                studies[key] = [None if best is None else round(100 * best, 2), done]
        connection.close()
    for database in databases():
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        rows = connection.execute(f"""select dataset, study, accuracy, json_extract(hyperparameters, '$.epochs') from evaluations
                                      where own and readout = 'last' and size = {SIZE} and accuracy is not null
                                      and label in ('lms', 'nlms')""").fetchall()
        connection.close()
        for dataset, study, accuracy, epochs in rows:
            match = study and NAME.match(study.removeprefix(DATASETS.get(dataset, "")))
            if match:
                variant = {None: "standard", "-center": "center", "-e10000": "e10000"}[match["variant"]]
                tests.setdefault((dataset, match["rule"], int(bool(match["leak"])), variant, match["model"]), []).append(
                    (100 * accuracy, epochs))
    rows = []
    for key in sorted(set(studies) | set(tests)):
        cv, done = studies.get(key, [None, 0])
        values = [v for v, _ in tests.get(key, [])]
        mean = sum(values) / len(values) if values else None
        std = (sum((v - mean) ** 2 for v in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else None
        epochs = sorted({e for _, e in tests.get(key, []) if e is not None})
        rows.append([*key, cv, done, None if mean is None else round(mean, 2), None if std is None else round(std, 2),
                     len(values), epochs[0] if len(epochs) == 1 else None])
    data = dict(date=datetime.now().strftime("%Y-%m-%d %H:%M"), n_trials=N_TRIALS, columns=[
        "dataset", "rule", "leak", "variant", "model", "cv", "trials", "test", "std", "seeds", "epochs"], rows=rows)
    page = PAGE.read_text()
    block = re.compile(r'(<script id="data" type="application/json">).*?(</script>)', re.DOTALL)
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("],[", "],\n[")
    PAGE.write_text(block.sub(lambda match: f"{match[1]}\n{text}\n{match[2]}", page))
    print(f"{PAGE}: {len(rows)} studies, {sum(r[9] > 0 for r in rows)} evaluated ({data['date']})")
