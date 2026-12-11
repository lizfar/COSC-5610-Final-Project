"""Compare the Cox model's expected survival with the survival that was recorded."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from config import N_SPLITS, RESULTS_DIR, SEED
from modeling.data import analysis_mask, load_cohort
from modeling.evaluate import _design_for_model, _fit_survival_model, _new_model
from modeling.features import choose_genes
from preprocessing.logutil import ok, step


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


def out_of_fold_survival(patients, genes, allowed_genes):
    time = patients["os_days"].to_numpy(dtype=float)
    event = patients["event"].to_numpy().astype(bool)
    grid = np.linspace(0, 1500, 151)
    predicted = np.full((len(patients), grid.size), np.nan)
    risk = np.full(len(patients), np.nan)
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (train_index, test_index) in enumerate(splitter.split(np.zeros(len(patients)), event), start=1):
        step(f"Beat fold {fold}: fitting the Cox model and saving its expected survival curve.")
        train_patients = patients.iloc[train_index]
        test_patients = patients.iloc[test_index]
        chosen = choose_genes(
            genes.iloc[train_index],
            train_patients["os_days"].to_numpy(),
            train_patients["event"].to_numpy(),
            allowed_genes,
        )
        design = _design_for_model("cox_full", chosen)
        train_x = design.fit_transform(train_patients, genes.iloc[train_index])
        test_x = design.transform(test_patients, genes.iloc[test_index])
        model = _new_model("cox_full", SEED + fold)
        _fit_survival_model(model, train_x, train_patients)
        risk[test_index] = model.predict(test_x)
        survival_functions = model.predict_survival_function(test_x)
        for row, survival_function in enumerate(survival_functions):
            predicted[test_index[row]] = survival_function(grid)
    return grid, risk, predicted, time, event


def main():
    try:
        step("Comparing the Cox model's expected survival with the recorded follow-up.")
        patients, genes = load_cohort("beat")
        other_patients, other_genes = load_cohort("tcga")
        keep = analysis_mask(patients)
        patients = patients.loc[keep].copy()
        genes = genes.loc[patients.index].copy()
        allowed = sorted(set(genes.columns) & set(other_genes.columns))
        grid, risk, predicted, time, event = out_of_fold_survival(patients, genes, allowed)
        labels = ["Q1 lowest risk", "Q2", "Q3", "Q4 highest risk"]
        groups = pd.Series(pd.qcut(risk, 4, labels=labels, duplicates="drop"))
        colors = ["#1b4f72", "#d68910", "#148f77", "#922b21"]
        plt.figure(figsize=(7.6, 5.0))
        for color, label in zip(colors, groups.cat.categories):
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
        plt.title("Beat AML: model expectation versus recorded survival")
        plt.xlim(0, 1500)
        plt.ylim(0, 1.02)
        plt.legend(frameon=False, fontsize=8, ncol=2)
        plt.tight_layout()
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "beat_cox_predicted_vs_actual.png"
        plt.savefig(path, dpi=140)
        plt.close()
        ok(f"Saved {path.name}.")
    except Exception as exc:
        raise RuntimeError(f"Could not draw predicted versus recorded survival: {exc}") from exc


if __name__ == "__main__":
    main()
