"""Cox versus random forest on the 2-year yes-or-no question."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from config import RESULTS_DIR, RSF_MAX_DEPTH, RSF_MIN_SAMPLES_LEAF, RSF_TREES, SEED
from modeling.clinical_model import clinical_matrix
from modeling.data import analysis_mask, load_cohort
from preprocessing.logutil import fail, ok, step

TWO_YEAR_DAY = 730
DEATH_IF_ALIVE_BELOW = 0.5
METRIC_NAMES = ["Accuracy", "Precision", "Sensitivity", "F1 score"]
COX_COLOR = "#1b4f72"
FOREST_COLOR = "#148f77"


def prepare(name):
    patients, _genes = load_cohort(name)
    return patients.loc[analysis_mask(patients)].copy()


def new_model(kind, random_state):
    if kind == "cox":
        return CoxPHSurvivalAnalysis(alpha=0.0)
    return RandomSurvivalForest(
        n_estimators=RSF_TREES,
        min_samples_leaf=RSF_MIN_SAMPLES_LEAF,
        max_depth=RSF_MAX_DEPTH,
        max_features="sqrt",
        n_jobs=-1,
        random_state=random_state,
    )


def chance_alive(model, features):
    survival_functions = model.predict_survival_function(features)
    return np.array([survival_function(TWO_YEAR_DAY) for survival_function in survival_functions], dtype=float)


def fitted_chance(train_features, train_time, train_event, test_features, kind):
    step(f"Fitting the {kind} model on all of Beat AML and scoring TCGA once.")
    model = new_model(kind, SEED)
    model.fit(train_features, Surv.from_arrays(train_event, train_time))
    return chance_alive(model, test_features)


def safe_rate(numerator, denominator):
    if denominator == 0:
        return 0.0
    return numerator / denominator


def classification_scores(chance, died):
    predicted_death = (chance < DEATH_IF_ALIVE_BELOW).astype(int)
    true_positive = int(((predicted_death == 1) & (died == 1)).sum())
    false_positive = int(((predicted_death == 1) & (died == 0)).sum())
    true_negative = int(((predicted_death == 0) & (died == 0)).sum())
    false_negative = int(((predicted_death == 0) & (died == 1)).sum())
    precision = safe_rate(true_positive, true_positive + false_positive)
    sensitivity = safe_rate(true_positive, true_positive + false_negative)
    accuracy = safe_rate(true_positive + true_negative, len(died))
    f1_score = safe_rate(2 * precision * sensitivity, precision + sensitivity)
    return {
        "total": int(len(died)),
        "deaths": int(died.sum()),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "percent": [accuracy * 100, precision * 100, sensitivity * 100, f1_score * 100],
    }


def known_outcomes(patients, chance):
    known = patients["os_2yr_death"].notna().to_numpy() & np.isfinite(chance)
    died = patients["os_2yr_death"].to_numpy()[known].astype(int)
    return chance[known], died


def draw(tcga_cox, tcga_forest, path):
    positions = np.arange(len(METRIC_NAMES))
    width = 0.36
    plt.figure(figsize=(8.4, 5.0))
    cox_bars = plt.bar(positions - width / 2, tcga_cox, width, color=COX_COLOR, label="Cox model")
    forest_bars = plt.bar(positions + width / 2, tcga_forest, width, color=FOREST_COLOR, label="Random forest")
    for bars in (cox_bars, forest_bars):
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2, height + 1.4, f"{height:.1f}%", ha="center", fontsize=10)
    plt.xticks(positions, METRIC_NAMES)
    plt.ylabel("Percent")
    plt.ylim(0, 112)
    plt.title("TCGA: dead by 2 years, yes or no\nAge, AML type, and chromosome risk")
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def report(name, kind, scores):
    step(
        f"{name} {kind}: {scores['total']} known outcomes, {scores['deaths']} deaths. "
        f"True positive {scores['true_positive']}, false positive {scores['false_positive']}, "
        f"true negative {scores['true_negative']}, false negative {scores['false_negative']}. "
        f"Accuracy {scores['percent'][0]:.1f}%, precision {scores['percent'][1]:.1f}%, "
        f"sensitivity {scores['percent'][2]:.1f}%, F1 {scores['percent'][3]:.1f}%."
    )


def main():
    try:
        step("Scoring the Cox model and the random forest as a 2-year yes-or-no prediction.")
        beat = prepare("beat")
        tcga = prepare("tcga")
        beat_x = clinical_matrix(beat).to_numpy(dtype=float)
        tcga_x = clinical_matrix(tcga).to_numpy(dtype=float)
        beat_time = beat["os_days"].to_numpy(dtype=float)
        beat_event = beat["event"].to_numpy().astype(bool)
        tcga_cox_chance = fitted_chance(beat_x, beat_time, beat_event, tcga_x, "cox")
        tcga_forest_chance = fitted_chance(beat_x, beat_time, beat_event, tcga_x, "forest")
        tcga_cox = classification_scores(*known_outcomes(tcga, tcga_cox_chance))
        tcga_forest = classification_scores(*known_outcomes(tcga, tcga_forest_chance))
        report("TCGA", "Cox", tcga_cox)
        report("TCGA", "random forest", tcga_forest)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "cox_forest_classification.png"
        draw(tcga_cox["percent"], tcga_forest["percent"], path)
        ok(f"Saved {path.name}.")
    except Exception as exc:
        fail(f"Could not draw the Cox versus forest classification graph: {exc}")
        raise


if __name__ == "__main__":
    main()
