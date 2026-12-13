"""
Page of the final evaluations of the studies: visualisations/résultats/evaluations.html, the test accuracy of each
evaluated reservoir (mean and standard deviation over its seeds), with its study (completed trials, best
cross-validation accuracy), filtered and sorted in the page. Its data (the block <script id="data">) are read from the
databases of the evaluations, outputs/<kind>/performances/<dataset>_db.sqlite3 (bachue.analysis.evaluations, to rebuild
first after new CSV files): one row per evaluated reservoir (dataset, kind, leak, rule, label, selection,
readout, model, size, study, own), from the root of a checkout:
    python -m bachue.analysis.evaluations && python -m bachue.analysis.evaluations_page
"""
import json
import re
import sqlite3
from datetime import datetime

from bachue.analysis.evaluations import databases
from bachue.common import OUTPUTS_DIR
from bachue.hpo.studies import N_TRIALS

PAGE = OUTPUTS_DIR.parent / "visualisations" / "résultats" / "evaluations.html"
COLUMNS = ("dataset", "kind", "leak", "rule", "label", "selection", "readout", "model", "size", "study", "own", "seeds",
           "accuracy", "std", "f1_macro", "cv_accuracy", "completed", "best_cv")
# (the standard deviation over the seeds computed here from the mean of the squares: SQLite may lack sqrt)
QUERY = """select dataset, kind, leak, rule, label, selection, readout, model, size, e.study, own, count(*),
           100 * avg(accuracy), 10000 * avg(accuracy * accuracy), round(100 * avg(f1_macro), 2),
           round(100 * avg(cv_accuracy), 2), s.completed, round(100 * s.best_cv_accuracy, 2)
           from evaluations e left join studies s on s.study = e.study
           group by kind, dataset, leak, label, readout, model, size, e.study, own"""

if __name__ == "__main__":
    rows = []
    for database in databases():
        connection = sqlite3.connect(f"file:{database}?mode=ro", uri=True)
        for *keys, n, mean, squares, f1, cv, completed, best in connection.execute(QUERY):
            std = (max(squares - mean ** 2, 0) * n / (n - 1)) ** 0.5 if n > 1 and mean is not None else None
            rows.append((*keys, n, None if mean is None else round(mean, 2), None if std is None else round(std, 2), f1,
                         cv, completed, best))
        connection.close()
    data = dict(date=datetime.now().strftime("%Y-%m-%d %H:%M"), n_trials=N_TRIALS, columns=COLUMNS,
                rows=sorted(rows, key=lambda row: [str(value) for value in row]))
    page = PAGE.read_text()
    block = re.compile(r'(<script id="data" type="application/json">).*?(</script>)', re.DOTALL)
    if not block.search(page):
        raise ValueError(f"{PAGE}: no block <script id=\"data\">")
    text = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("],[", "],\n[")
    PAGE.write_text(block.sub(lambda match: f"{match[1]}\n{text}\n{match[2]}", page))
    print(f"{PAGE}: {len(rows)} evaluated reservoirs, {sum(row[11] for row in rows)} seeds ({data['date']})")
