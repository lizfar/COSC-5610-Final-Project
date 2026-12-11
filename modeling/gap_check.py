"""Measure the gap between expected and recorded survival on the Beat Cox graph."""

import numpy as np

from modeling.data import analysis_mask, load_cohort
from modeling.plot_predicted_vs_actual import kaplan_meier, out_of_fold_survival
from preprocessing.logutil import step

CHECK_DAYS = [180, 365, 730]


def survival_at(curve_time, curve_survival, day):
    eligible = curve_time <= day
    if not np.any(eligible):
        return 1.0
    return float(curve_survival[np.where(eligible)[0][-1]])


def main():
    patients, genes = load_cohort("beat")
    _other, other_genes = load_cohort("tcga")
    keep = analysis_mask(patients)
    patients = patients.loc[keep].copy()
    genes = genes.loc[patients.index].copy()
    allowed = sorted(set(genes.columns) & set(other_genes.columns))
    grid, risk, predicted, time, event = out_of_fold_survival(patients, genes, allowed)
    labels = ["Q1 lowest risk", "Q2", "Q3", "Q4 highest risk"]
    order = np.argsort(risk)
    edges = np.array_split(order, 4)
    step("Gap is expected chance minus recorded chance, in percentage points.")
    for label, index in zip(labels, edges):
        observed_time, observed_survival = kaplan_meier(time[index], event[index])
        for day in CHECK_DAYS:
            observed = survival_at(observed_time, observed_survival, day)
            nearest = int(np.argmin(np.abs(grid - day)))
            expected = float(np.nanmean(predicted[index, nearest]))
            gap = (expected - observed) * 100
            print(f"{label} day {day}: expected {expected:.1%} recorded {observed:.1%} gap {gap:+.1f} points")


if __name__ == "__main__":
    main()
