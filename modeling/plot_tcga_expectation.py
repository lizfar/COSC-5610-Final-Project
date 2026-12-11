"""TCGA: expected survival versus recorded survival, for the Cox model and the random forest."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from config import RESULTS_DIR, RSF_MAX_DEPTH, RSF_MIN_SAMPLES_LEAF, RSF_TREES, SEED
from modeling.clinical_model import clinical_matrix
from modeling.data import analysis_mask, load_cohort
from modeling.plot_forest_expectation import kaplan_meier
from preprocessing.logutil import fail, ok, step

PLOT_MAX_DAYS = 1500
PLOT_GRID_POINTS = 151
CHECK_DAYS = [180, 365, 730]
QUARTILE_LABELS = ["Q1 lowest risk", "Q2", "Q3", "Q4 highest risk"]
CURVE_COLORS = ["#1b4f72", "#d68910", "#148f77", "#922b21"]


def prepare(name):
    patients, _genes = load_cohort(name)
    return patients.loc[analysis_mask(patients)].copy()


def new_model(kind):
    if kind == "cox":
        return CoxPHSurvivalAnalysis(alpha=0.0)
    return RandomSurvivalForest(
        n_estimators=RSF_TREES,
        min_samples_leaf=RSF_MIN_SAMPLES_LEAF,
        max_depth=RSF_MAX_DEPTH,
        max_features="sqrt",
        n_jobs=-1,
        random_state=SEED,
    )


def predict_survival(model, features):
    grid = np.linspace(0, PLOT_MAX_DAYS, PLOT_GRID_POINTS)
    predicted = np.full((len(features), grid.size), np.nan)
    try:
        survival_functions = model.predict_survival_function(features)
        for row, survival_function in enumerate(survival_functions):
            predicted[row] = survival_function(grid)
    except Exception as exc:
        fail(f"Could not read the survival curves: {exc}")
        raise
    return grid, predicted


def draw(kind, grid, risk, predicted, time, event, path):
    groups = pd.Series(pd.qcut(risk, 4, labels=QUARTILE_LABELS, duplicates="drop"))
    title = "Cox model" if kind == "cox" else "Random forest"
    plt.figure(figsize=(7.6, 5.0))
    gaps = []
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
        for day in CHECK_DAYS:
            recorded_at = float(observed_survival[observed_time <= day][-1])
            expected_at = float(expected[np.argmin(np.abs(grid - day))])
            gaps.append(abs(expected_at - recorded_at))
            step(
                f"TCGA {title} {label} day {day}: recorded {recorded_at:.3f}, "
                f"expected {expected_at:.3f}, gap {expected_at - recorded_at:+.3f}."
            )
    plt.xlabel("Days from diagnosis")
    plt.ylabel("Chance of still being alive")
    plt.title(f"TCGA: {title} expectation versus recorded survival\nAge, AML type, and chromosome risk")
    plt.xlim(0, PLOT_MAX_DAYS)
    plt.ylim(0, 1.02)
    plt.legend(frameon=False, fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()
    ok(f"Saved {path.name}. Average absolute gap {float(np.mean(gaps)):.3f}.")


def main():
    try:
        step("Training on Beat AML and drawing the TCGA expectation graphs.")
        beat = prepare("beat")
        tcga = prepare("tcga")
        beat_x = clinical_matrix(beat).to_numpy(dtype=float)
        tcga_x = clinical_matrix(tcga).to_numpy(dtype=float)
        beat_time = beat["os_days"].to_numpy(dtype=float)
        beat_event = beat["event"].to_numpy().astype(bool)
        tcga_time = tcga["os_days"].to_numpy(dtype=float)
        tcga_event = tcga["event"].to_numpy().astype(bool)
        outcome = Surv.from_arrays(beat_event, beat_time)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        for kind, filename in (
            ("cox", "tcga_cox_predicted_vs_actual.png"),
            ("forest", "tcga_forest_predicted_vs_actual.png"),
        ):
            step(f"Fitting the {kind} model on Beat AML.")
            model = new_model(kind)
            model.fit(beat_x, outcome)
            risk = model.predict(tcga_x)
            grid, predicted = predict_survival(model, tcga_x)
            draw(kind, grid, risk, predicted, tcga_time, tcga_event, RESULTS_DIR / filename)
    except Exception as exc:
        fail(f"Could not draw the TCGA expectation graphs: {exc}")
        raise


if __name__ == "__main__":
    main()
