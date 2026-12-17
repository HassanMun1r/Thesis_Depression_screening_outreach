"""Build the report tables from the CSV files written by Outreach_analysis_concise.ipynb.

Every results table in the report (Tables I to XVI) is formatted here from saved
notebook output. Nothing is re-estimated, except that Table III takes weighted means
and shares from the saved cohort file.

Usage:   python report_tables.py [path/to/outreach_results]
Default: the NHANES_OUTREACH_OUTPUT environment variable, or ./outreach_results
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PERIODS = ["2015-2016", "2017-March-2020", "2021-2023"]
TESTS = PERIODS[1:]
PERIOD_LABELS = dict(zip(PERIODS, ["2015–2016", "2017–Mar 2020", "2021–2023"]))
WITHHELD = "Withheld"

# Natural display order of the groups in each domain. "Unknown" always comes last.
DOMAINS = {
    "age_band": ("Age group", {"20–39": "20–39 years", "40–59": "40–59 years", "60+": "60 years or older"}),
    "sex": ("Sex", {"Female": "Female", "Male": "Male"}),
    "coverage": ("Coverage type", {
        "Private": "Private", "Medicare": "Medicare", "Medicaid / CHIP": "Medicaid or CHIP",
        "Medicare + Medicaid": "Medicare and Medicaid", "Other": "Other", "Unknown": "Unknown"}),
    "poverty_band": ("Family income-to-poverty ratio", {
        "Below 1": "Below 1.0", "1 to <2": "1.0 to below 2.0", "2 to <4": "2.0 to below 4.0",
        "4+": "4.0 or above", "Unknown": "Unknown"}),
    "education": ("Education", {
        "Below high school": "Below high school", "High school / GED": "High school or GED",
        "Some college / AA": "Some college or associate degree", "College graduate+": "College graduate or above"}),
    "marital": ("Marital status", {
        "Partnered": "Partnered", "Previously married": "Previously married", "Never married": "Never married"}),
    "race_ethnicity": ("Race and ethnicity", {
        "Non-Hispanic White": "Non-Hispanic White", "Non-Hispanic Black": "Non-Hispanic Black",
        "Mexican American": "Mexican American", "Other Hispanic": "Other Hispanic",
        "Non-Hispanic Asian": "Non-Hispanic Asian", "Other / multiracial": "Other or multiracial"}),
    "self_rated_health": ("Self-rated health", {
        name: name for name in ["Excellent", "Very good", "Good", "Fair", "Poor", "Unknown"]}),
}
PREDICTORS = {
    "age": "Age", "sex": "Sex", "coverage": "Coverage type", "diabetes": "Diagnosed diabetes",
    "hypertension": "Diagnosed hypertension", "race_ethnicity": "Race and ethnicity", "education": "Education",
    "marital": "Marital status", "poverty_ratio": "Income-to-poverty ratio",
    "sleep_hours": "Workday sleep duration", "self_rated_health": "Self-rated health",
    "usual_care": "Usual source of care",
}
MODELS = {
    ("Benchmark", "Prevalence"): "Constant prevalence", ("Insurer", "Logistic"): "Insurer logistic",
    ("Insurer", "Boosting"): "Insurer boosting", ("Expanded", "Logistic"): "Expanded logistic",
    ("Expanded", "Boosting"): "Expanded boosting",
}
METHODS = {
    "Frozen": "Frozen model", "Intercept": "Intercept correction",
    "Intercept and slope": "Intercept and slope", "Local refit": "Local refit",
}
TERMS = {
    "age_decades": "Age (per 10 years)", "female": "Female", "diagnosed_diabetes": "Diagnosed diabetes",
    "diagnosed_hypertension": "Diagnosed hypertension", "coverage_medicare": "Medicare",
    "coverage_medicaid": "Medicaid", "coverage_other": "Other coverage",
    "poverty_ratio": "Income-to-poverty ratio (per unit)", "sleep_hours": "Workday sleep (per hour)",
    "self_rated_health_score": "Self-rated health (per step towards poor)", "usual_care": "Usual source of care",
    "education_College graduate+": "College graduate or above",
    "education_High school / GED": "High school or GED",
    "education_Some college / AA": "Some college or associate degree",
    "marital_Partnered": "Partnered", "marital_Previously married": "Previously married",
    "race_ethnicity_Non-Hispanic Asian": "Non-Hispanic Asian",
    "race_ethnicity_Non-Hispanic Black": "Non-Hispanic Black",
    "race_ethnicity_Non-Hispanic White": "Non-Hispanic White",
    "race_ethnicity_Other / multiracial": "Other or multiracial",
    "race_ethnicity_Other Hispanic": "Other Hispanic",
}


def interval(row: pd.Series, digits: int = 1) -> str:
    """Format an estimate with its 95% interval, using a true minus sign."""
    if pd.isna(row["estimate"]):
        return "–"
    joiner = " to " if row["low95"] < 0 else "–"
    text = f"{row['estimate']:.{digits}f} ({row['low95']:.{digits}f}{joiner}{row['high95']:.{digits}f})"
    return text.replace("-", "−")


def setting(algorithm: str, parameter: float) -> str:
    return f"C = {float(parameter)}" if algorithm == "Logistic" else f"{parameter:.0f} leaves"


def algorithm_name(algorithm: str) -> str:
    return "Logistic regression" if algorithm == "Logistic" else "Gradient boosting"


def one(frame: pd.DataFrame, **keys: object) -> pd.Series:
    """Return the single row that matches the keys, and stop if there is not exactly one."""
    for column, value in keys.items():
        frame = frame[frame[column].eq(value)]
    if len(frame) != 1:
        raise ValueError(f"Expected one row for {keys}, found {len(frame)}")
    return frame.iloc[0]


def cohort_flow(read) -> pd.DataFrame:
    flow, need = read("cohort_flow"), read("weighted_need")
    stages = {"Interviewed": "Interviewed", "Age 20+": "Aged 20 or older",
              "Positive exam weight": "Examined with positive weight",
              "Insured": "Insured after coverage recoding", "All nine PHQ responses": "Completed all nine items"}
    rows = [[label] + [f"{one(flow, cycle=cy, stage=stage).remaining:,}" for cy in PERIODS]
            for stage, label in stages.items()]
    rows.append(["Screened positive"] + [f"{one(need, cycle=cy, domain='overall').events:,}" for cy in PERIODS])
    return pd.DataFrame(rows, columns=["Eligibility stage", *PERIOD_LABELS.values()])


def missing_values(read) -> pd.DataFrame:
    audit = read("predictor_audit")
    rows = []
    for feature, label in PREDICTORS.items():
        cells = [one(audit, cycle=cy, feature=feature) for cy in PERIODS]
        use = "Both" if cells[0].model_use == "Insurer + expanded" else "Expanded"
        rows.append([label, use] + [f"{c.missing_pct:.1f}" for c in cells])
    return pd.DataFrame(rows, columns=["Predictor", "Model use", *PERIOD_LABELS.values()])


def cohort_characteristics(read) -> pd.DataFrame:
    cohort = read("insured_adult_cohort")
    periods = {cy: cohort[cohort.cycle.eq(cy)] for cy in PERIODS}

    def mean(d: pd.DataFrame, column: str) -> str:
        known = d[d[column].notna()]
        return f"{np.average(known[column], weights=known.weight):.1f}"

    rows = [["Participants (unweighted)"] + [f"{len(d):,}" for d in periods.values()]]
    for label, column in [("Mean age (years)", "age"), ("Mean workday sleep (hours)", "sleep_hours"),
                          ("Mean PHQ-9 total", "phq9")]:
        rows.append([label] + [mean(d, column) for d in periods.values()])
    for domain, (title, names) in DOMAINS.items():
        shares = {cy: 100 * d.groupby(domain).weight.sum() / d.weight.sum() for cy, d in periods.items()}
        rows.append([f"{title} (%)", "", "", ""])
        rows += [[f"  {label}"] + [f"{shares[cy].get(name, 0):.1f}" for cy in PERIODS] for name, label in names.items()]
    return pd.DataFrame(rows, columns=["Characteristic", *PERIOD_LABELS.values()])


def prevalence_by_group(read) -> pd.DataFrame:
    need = read("weighted_need").rename(columns={"rate_pct": "estimate", "low95_pct": "low95", "high95_pct": "high95"})

    def cells(domain: str, group: str) -> list[str]:
        found = [one(need, cycle=cy, domain=domain, group=group) for cy in PERIODS]
        return [interval(r) if r.status == "Publish" else WITHHELD for r in found]

    rows = [["All insured adults", *cells("overall", "All")]]
    for domain, (title, names) in DOMAINS.items():
        if domain == "self_rated_health":
            continue
        rows.append([title, "", "", ""])
        rows += [[f"  {label}", *cells(domain, name)] for name, label in names.items()
                 if not (domain == "coverage" and name == "Unknown")]
    return pd.DataFrame(rows, columns=["Group", *PERIOD_LABELS.values()])


def selected_settings(read) -> pd.DataFrame:
    locked = read("locked_settings")
    rows = []
    for feature_set, algorithm in list(MODELS)[1:]:
        r = one(locked, feature_set=feature_set, algorithm=algorithm)
        rows.append([feature_set, algorithm_name(algorithm),
                     setting(algorithm, r.parameter), f"{r.yield_per_100:.1f}", f"{r.ap:.3f}"])
    return pd.DataFrame(rows, columns=["Predictor set", "Algorithm", "Selected setting", "Positives per 100",
                                       "Average precision"])


def frozen_performance(read) -> pd.DataFrame:
    perf = read("frozen_performance")
    rows = []
    for (feature_set, algorithm), label in MODELS.items():
        early, late = [one(perf, cycle=cy, feature_set=feature_set, algorithm=algorithm) for cy in TESTS]
        rows.append([label, f"{early.auroc:.3f}", f"{late.auroc:.3f}", f"{late.predicted_pct:.1f}%",
                     f"{late.observed_pct:.1f}%", f"{late.recall_pct:.1f}%"])
    return pd.DataFrame(rows, columns=["Model", "AUROC 2017–Mar 2020", "AUROC 2021–2023", "Predicted 2021–2023",
                                       "Observed 2021–2023", "Recall 2021–2023"])


def calibration_table(read) -> pd.DataFrame:
    cal = read("calibration_intervals")
    rows = []
    for (feature_set, algorithm), label in MODELS.items():
        cells = [interval(one(cal, cycle=cy, feature_set=feature_set, algorithm=algorithm, metric=metric), 2)
                 for cy in TESTS for metric in ["calibration_intercept", "calibration_slope"]]
        rows.append([label, *cells])
    return pd.DataFrame(rows, columns=["Model", "Intercept 2017–Mar 2020", "Slope 2017–Mar 2020",
                                       "Intercept 2021–2023", "Slope 2021–2023"])


def updating_cells(r: pd.Series) -> list[str]:
    gap = f"{r.gap_pp:.1f}".replace("-", "−").replace("−0.0", "0.0")
    return [f"{r.predicted_pct:.1f}%", gap, f"{r.brier:.3f}", f"{r.auroc:.3f}", f"{r.yield_per_100:.1f}"]


UPDATING_COLUMNS = ["Mean predicted", "Gap (pp)", "Brier score", "AUROC", "Positives per 100"]


def updating_insurer(read) -> pd.DataFrame:
    updates = read("refit_and_recalibration")
    rows = [[label, *updating_cells(one(updates, cycle=TESTS[1], feature_set="Insurer", algorithm="Logistic",
                                        method=method))] for method, label in METHODS.items()]
    return pd.DataFrame(rows, columns=["Version", *UPDATING_COLUMNS])


def subgroup_row(sub: pd.DataFrame, domain: str, group: str) -> pd.Series:
    return one(sub, cycle=TESTS[1], feature_set="Insurer", algorithm="Logistic", domain=domain, group=group)


def percent(value: float, digits: int = 1, sign: str = "") -> str:
    if pd.isna(value):
        return WITHHELD
    digits = 3 if 0 < value < 0.1 else digits
    return f"{value:.{digits}f}{sign}"


def first_wave_reach(read) -> pd.DataFrame:
    sub = read("subgroup_performance")
    groups = [("Women", "sex", "Female"), ("Men", "sex", "Male"), ("Medicaid or CHIP", "coverage", "Medicaid / CHIP"),
              ("Medicare and Medicaid", "coverage", "Medicare + Medicaid"), ("Medicare", "coverage", "Medicare"),
              ("Private", "coverage", "Private")]
    rows = []
    for label, domain, group in groups:
        r = subgroup_row(sub, domain, group)
        rows.append([label, percent(r.outreach_pct, sign="%"), percent(r.recall_pct, sign="%"), percent(r.precision_pct)])
    return pd.DataFrame(rows, columns=["Group", "Group selected", "Positive cases reached", "Positives per 100 selected"])


def rule_comparison(read) -> pd.DataFrame:
    rules = read("rule_comparison")
    names = {"Random order": "Random order", "Age and sex": "Age and sex rule", "Coverage": "Coverage rule",
             "Age, sex and coverage": "Age, sex and coverage rule", "Insurer / Logistic": "Insurer logistic"}
    rows = []
    for policy, label in names.items():
        cells = []
        for cy in TESTS:
            for metric in ["yield_per_100", "model_advantage"]:
                cells.append(interval(one(rules, cycle=cy, population="All insured adults", policy=policy, metric=metric))
                             if not (metric == "model_advantage" and policy == "Insurer / Logistic") else "–")
        rows.append([label, *cells])
    return pd.DataFrame(rows, columns=["Policy", "Yield 2017–Mar 2020", "Model minus policy 2017–Mar 2020",
                                       "Yield 2021–2023", "Model minus policy 2021–2023"])


def private_only(read) -> pd.DataFrame:
    rules = read("rule_comparison")
    names = {"Random order": "Random order", "Age, sex and coverage": "Age and sex rule",
             "Insurer / Logistic": "Insurer logistic", "Insurer / Boosting": "Insurer boosting",
             "Expanded / Logistic": "Expanded logistic", "Expanded / Boosting": "Expanded boosting"}
    rows = []
    for policy, label in names.items():
        early, late, recall = [one(rules, cycle=cy, population="Private coverage", policy=policy, metric=metric)
                               for cy, metric in [(TESTS[0], "yield_per_100"), (TESTS[1], "yield_per_100"),
                                                  (TESTS[1], "recall_pct")]]
        # A constant score reaches exactly 20% of positives in every replicate, so it has no interval.
        reached = f"{recall.estimate:.1f}" if policy == "Random order" else interval(recall)
        rows.append([label, interval(early), interval(late), reached])
    return pd.DataFrame(rows, columns=["Policy", "Yield 2017–Mar 2020", "Yield 2021–2023", "Recall (%) 2021–2023"])


def subgroup_performance(read) -> pd.DataFrame:
    sub = read("subgroup_performance")
    measures = ["outreach_pct", "precision_pct", "recall_pct", "calibration_gap_pp", "missed_per_100"]
    rows = []
    for domain, (title, names) in DOMAINS.items():
        if domain == "self_rated_health":
            continue
        rows.append([title, *[""] * len(measures)])
        for name, label in names.items():
            r = subgroup_row(sub, domain, name) if name != "Unknown" or domain == "poverty_band" else None
            # Groups whose prevalence is withheld have no row in the report table.
            if r is not None and r.prevalence_status == "Publish":
                rows.append([f"  {label}", *[percent(r[m]) for m in measures]])
    return pd.DataFrame(rows, columns=["Group", "Selected (%)", "Precision (%)", "Recall (%)", "Calibration gap (pp)",
                                       "Missed per 100"])


def tuning_grid(read) -> pd.DataFrame:
    grid, locked = read("tuning_grid"), read("locked_settings")
    rows = []
    for feature_set, algorithm in list(MODELS)[1:]:
        chosen = one(locked, feature_set=feature_set, algorithm=algorithm).parameter
        part = grid[grid.feature_set.eq(feature_set) & grid.algorithm.eq(algorithm)].sort_values("parameter")
        for r in part.itertuples():
            rows.append([feature_set, algorithm_name(algorithm), setting(algorithm, r.parameter),
                         f"{r.yield_mean:.1f}", f"{r.yield_min:.1f}–{r.yield_max:.1f}", f"{r.ap_mean:.3f}",
                         "Yes" if r.parameter == chosen else ""])
    return pd.DataFrame(rows, columns=["Predictor set", "Algorithm", "Setting", "Positives per 100",
                                       "Range over folds", "Average precision", "Selected"])


def updating_all(read) -> pd.DataFrame:
    updates = read("refit_and_recalibration")
    rows = []
    for cy in TESTS:
        for (feature_set, algorithm), model in list(MODELS.items())[1:]:
            rows.append([f"{model}, {PERIOD_LABELS[cy]}", *[""] * len(UPDATING_COLUMNS)])
            rows += [[f"  {label}", *updating_cells(one(updates, cycle=cy, feature_set=feature_set,
                                                        algorithm=algorithm, method=method))]
                     for method, label in METHODS.items()]
    return pd.DataFrame(rows, columns=["Version", *UPDATING_COLUMNS])


def interaction_tests(read) -> pd.DataFrame:
    rows = [[r.feature_set, f"{r.complete_n:,}", f"{r.events:,}", f"{r.adjusted_wald_f:.2f}",
             f"{r.numerator_df} and {r.denominator_df}", f"{r.p_value:.2g}"]
            for r in read("interaction_tests").itertuples()]
    return pd.DataFrame(rows, columns=["Predictor set", "Complete cases", "Positive screens", "Adjusted F",
                                       "Degrees of freedom", "p-value"])


def interaction_terms(read) -> pd.DataFrame:
    terms = read("interaction_terms")
    terms["estimate"] = terms.post_pre_odds_ratio_ratio
    terms["name"] = terms.interaction.str.removeprefix("post_x_")
    rows = []
    for name, label in TERMS.items():
        cells = []
        for feature_set in ["Insurer", "Expanded"]:
            found = terms[terms.feature_set.eq(feature_set) & terms.name.eq(name)]
            cells.append(interval(found.iloc[0], 2) if len(found) else "–")
        rows.append([label, *cells])
    if len(terms) != sum(cell != "–" for row in rows for cell in row[1:]):
        raise ValueError("An interaction term has no label in TERMS")
    return pd.DataFrame(rows, columns=["Predictor", "Insurer fields", "Expanded fields"])


REPORT_TABLES = {
    "table_01_cohort_flow": cohort_flow,
    "table_02_missing_values": missing_values,
    "table_03_cohort_characteristics": cohort_characteristics,
    "table_04_prevalence_by_group": prevalence_by_group,
    "table_05_selected_settings": selected_settings,
    "table_06_frozen_performance": frozen_performance,
    "table_07_calibration": calibration_table,
    "table_08_updating_insurer_logistic": updating_insurer,
    "table_09_first_wave_reach": first_wave_reach,
    "table_10_rule_comparison": rule_comparison,
    "table_11_private_coverage_only": private_only,
    "table_12_subgroup_performance": subgroup_performance,
    "table_13_tuning_grid": tuning_grid,
    "table_14_updating_all_models": updating_all,
    "table_15_interaction_tests": interaction_tests,
    "table_16_interaction_terms": interaction_terms,
}


def build_report_tables(output: Path) -> dict[str, pd.DataFrame]:
    """Write every report table to <output>/report_tables and return them by name."""
    folder = output / "report_tables"
    folder.mkdir(parents=True, exist_ok=True)

    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(output / "tables" / f"{name}.csv")

    built = {name: build(read) for name, build in REPORT_TABLES.items()}
    for name, table in built.items():
        table.to_csv(folder / f"{name}.csv", index=False)
    return built


if __name__ == "__main__":
    default = os.environ.get("NHANES_OUTREACH_OUTPUT", "outreach_results")
    target = Path(sys.argv[1] if len(sys.argv) > 1 else default)
    print(f"Wrote {len(build_report_tables(target))} tables to {target / 'report_tables'}")
