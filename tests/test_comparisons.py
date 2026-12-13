import pandas as pd

from bachue.analysis.comparisons import compare_rules, save_comparisons


def results(rules):
    return pd.DataFrame([dict(condition="mean_hag", network_size=500, seed=seed, rule=rule, accuracy=0.8 + 0.01 * seed + bonus)
                         for rule, bonus in rules for seed in range(5)])


def test_comparisons_saved_unless_empty(tmp_path):
    # a single rule (the studies of a rule on their own reservoirs): nothing to pair with ridge, no file written
    single = compare_rules(results([("nlms", 0.0)]))
    save_comparisons(single, tmp_path / "analysis" / "single_comparisons.csv")
    assert single.empty and not (tmp_path / "analysis").exists()
    # several rules on the same reservoirs: each rule paired with ridge by seed
    paired = compare_rules(results([("ridge", 0.0), ("nlms", -0.02)]))
    save_comparisons(paired, tmp_path / "analysis" / "paired_comparisons.csv")
    saved = pd.read_csv(tmp_path / "analysis" / "paired_comparisons.csv")
    assert list(saved.rule) == ["nlms"] and saved.nb_seeds[0] == 5 and abs(saved.mean_diff[0] + 0.02) < 1e-12
