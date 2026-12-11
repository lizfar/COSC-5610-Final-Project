"""Beat AML: random-forest expected survival versus the survival that was recorded."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.util import Surv

from config import N_SPLITS, RESULTS_DIR, RSF_MAX_DEPTH, RSF_MIN_SAMPLES_LEAF, RSF_TREES, SEED
from modeling.clinical_model import clinical_matrix
from modeling.data import analysis_mask, load_cohort
from preprocessing.logutil import fail, ok, step

PLOT_MAX_DAYS = 1500
PLOT_GRID_POINTS = 151
QUARTILE_LABELS = ["Q1 lowest risk", "Q2", "Q3", "Q4 highest risk"]
CURVE_COLORS = ["#1b4f72", "#d68910", "#148f77", "#922b21"]


def kaplan_meier(time, event):
    order = np.argsort(time)
    time = np.asarray(time, dtype=float)[order]
    event = np.asarray(event).astype(bool)[order]
    survival = 1.0
    curve_time = [0.0]
    curve_survival = [1.0]
    index = 0
    while index < time.size:
        end = index + 1
        while end < time.size and time[end] == time[index]:
            end += 1
        deaths = int(event[index:end].sum())
        at_risk = time.size - index
        if at_risk and deaths:
            survival *= 1 - deaths / at_risk
            curve_time.append(float(time[index]))
            curve_survival.append(float(survival))
        index = end
    return np.asarray(curve_time), np.asarray(curve_survival)


def new_forest(random_state):
    return RandomSurvivalForest(
        n_estimators=RSF_TREES,
        min_samples_leaf=RSF_MIN_SAMPLES_LEAF,
        max_depth=RSF_MAX_DEPTH,
        max_features="sqrt",
        n_jobs=-1,
        random_state=random_state,
    )


def out_of_fold_survival(features, time, event):
    grid = np.linspace(0, PLOT_MAX_DAYS, PLOT_GRID_POINTS)
    predicted = np.full((len(time), grid.size), np.nan)
    risk = np.full(len(time), np.nan)
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (train_index, test_index) in enumerate(splitter.split(features, event), start=1):
        step(f"Beat fold {fold}: fitting the random forest and saving its expected survival curve.")
        try:
            model = new_forest(SEED + fold)
            model.fit(features[train_index], Surv.from_arrays(event[train_index], time[train_index]))
            risk[test_index] = model.predict(features[test_index])
            survival_functions = model.predict_survival_function(features[test_index])
            for row, survival_function in enumerate(survival_functions):
                predicted[test_index[row]] = survival_function(grid)
        except Exception as exc:
            fail(f"Fold {fold} failed: {exc}")
            raise
    return grid, risk, predicted


def main():
    try:
        step("Comparing the random forest's expected survival with the recorded follow-up.")
        patients, _genes = load_cohort("beat")
        patients = patients.loc[analysis_mask(patients)].copy()
        features = clinical_matrix(patients).to_numpy(dtype=float)
        time = patients["os_days"].to_numpy(dtype=float)
        event = patients["event"].to_numpy().astype(bool)
        grid, risk, predicted = out_of_fold_survival(features, time, event)
        groups = pd.Series(pd.qcut(risk, 4, labels=QUARTILE_LABELS, duplicates="drop"))
        plt.figure(figsize=(7.6, 5.0))
        for color, label in zip(CURVE_COLORS, groups.cat.categories):
            mask = (groups == label).to_numpy()
            observed_time, observed_survival = kaplan_meier(time[mask], event[mask])
            expected = np.nanmean(predicted[mask], axis=0)
            count = int(mask.sum())
            plt.step(
                observed_time,
                observed_survival,
                where="post",
                color=color,
                linewidth=2,
                label=f"{label} recorded (n={count})",
            )
            plt.plot(
                grid,
                expected,
                color=color,
                linestyle="--",
                linewidth=1.5,
                label=f"{label} model expected",
            )
        plt.xlabel("Days from diagnosis")
        plt.ylabel("Chance of still being alive")
        plt.title(
            "Beat AML: random forest expectation versus recorded survival\n"
            "Age, AML type, and chromosome risk"
        )
        plt.xlim(0, PLOT_MAX_DAYS)
        plt.ylim(0, 1.02)
        plt.legend(frameon=False, fontsize=8, ncol=2)
        plt.tight_layout()
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "beat_forest_predicted_vs_actual.png"
        plt.savefig(path, dpi=140)
        plt.close()
        ok(f"Saved {path.name}. Patients scored: {len(patients)}.")
    except Exception as exc:
        fail(f"Could not draw the random forest expectation graph: {exc}")
        raise


if __name__ == "__main__":
    main()
