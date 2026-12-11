"""Save the clinical-model curves and the comparison with the age-only model."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from config import N_SPLITS, RESULTS_DIR, SEED
from modeling.clinical_model import clinical_matrix, cross_validate_clinical, fit_clinical_cox
from modeling.data import analysis_mask, load_cohort
from modeling.metrics import concordance
from preprocessing.logutil import ok, step


def prepare(name):
    patients, _genes = load_cohort(name)
    keep = analysis_mask(patients)
    return patients.loc[keep].copy()


def age_only(patients):
    features = (patients["age_years"].to_numpy(dtype=float) / 10.0).reshape(-1, 1)
    time = patients["os_days"].to_numpy(dtype=float)
    event = patients["event"].to_numpy().astype(bool)
    train_scores = []
    test_scores = []
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for train_index, test_index in splitter.split(features, event):
        model = CoxPHSurvivalAnalysis(alpha=0.0)
        model.fit(features[train_index], Surv.from_arrays(event[train_index], time[train_index]))
        train_scores.append(concordance(time[train_index], event[train_index], model.predict(features[train_index])))
        test_scores.append(concordance(time[test_index], event[test_index], model.predict(features[test_index])))
    model = CoxPHSurvivalAnalysis(alpha=0.0)
    model.fit(features, Surv.from_arrays(event, time))
    return float(np.mean(train_scores)), float(np.mean(test_scores)), model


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
    return curve_time, curve_survival


def quartile_curves(patients, risk):
    labels = ["Q1 lowest risk", "Q2", "Q3", "Q4 highest risk"]
    groups = pd.Series(pd.qcut(risk, 4, labels=labels, duplicates="drop"))
    time = patients["os_days"].to_numpy(dtype=float)
    event = patients["event"].to_numpy().astype(bool)
    curves = []
    for label in groups.cat.categories:
        mask = (groups == label).to_numpy()
        curve_time, curve_survival = kaplan_meier(time[mask], event[mask])
        curves.append(
            {
                "label": str(label),
                "n": int(mask.sum()),
                "time": [round(value, 1) for value in curve_time],
                "survival": [round(value, 4) for value in curve_survival],
            }
        )
    return curves


def save_curve_plot(curves, title, path):
    colors = ["#1b4f72", "#148f77", "#d68910", "#922b21"]
    plt.figure(figsize=(7.2, 4.8))
    for color, series in zip(colors, curves):
        plt.step(
            series["time"],
            series["survival"],
            where="post",
            color=color,
            label=f"{series['label']} (n={series['n']})",
        )
    plt.xlabel("Days from diagnosis")
    plt.ylabel("Chance of still being alive")
    plt.title(title)
    plt.ylim(0, 1.02)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def main():
    try:
        step("Drawing the clinical model curves and the comparison with age alone.")
        beat = prepare("beat")
        tcga = prepare("tcga")
        target = prepare("target")
        beat_clinical = cross_validate_clinical(beat)
        model, _columns = fit_clinical_cox(beat)
        tcga_risk = model.predict(clinical_matrix(tcga).to_numpy(dtype=float))
        tcga_clinical = concordance(
            tcga["os_days"].to_numpy(dtype=float),
            tcga["event"].to_numpy().astype(bool),
            tcga_risk,
        )
        target_clinical = cross_validate_clinical(target)
        age_train, age_cv, age_model = age_only(beat)
        target_age_train, target_age_cv, _target_age_model = age_only(target)
        tcga_age = concordance(
            tcga["os_days"].to_numpy(dtype=float),
            tcga["event"].to_numpy().astype(bool),
            age_model.predict((tcga["age_years"].to_numpy(dtype=float) / 10.0).reshape(-1, 1)),
        )
        beat_curves = quartile_curves(beat, beat_clinical["oof_risk"])
        tcga_curves = quartile_curves(tcga, tcga_risk)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        save_curve_plot(
            beat_curves,
            "Beat AML clinical model, cross-validated risk",
            RESULTS_DIR / "clinical_beat_quartiles.png",
        )
        save_curve_plot(
            tcga_curves,
            "TCGA scored by the Beat AML clinical model",
            RESULTS_DIR / "clinical_tcga_quartiles.png",
        )
        summary = {
            "age": {
                "beat_train": age_train,
                "beat_cv": age_cv,
                "tcga": tcga_age,
                "target_train": target_age_train,
                "target_cv": target_age_cv,
            },
            "clinical": {
                "beat_train": beat_clinical["train_cindex"],
                "beat_cv": beat_clinical["cv_cindex"],
                "tcga": tcga_clinical,
                "target_train": target_clinical["train_cindex"],
                "target_cv": target_clinical["cv_cindex"],
            },
            "curves": {"beat": beat_curves, "tcga": tcga_curves},
        }
        with open(RESULTS_DIR / "clinical_comparison.json", "w", encoding="utf-8") as handle:
            json.dump(summary, handle)
        ok("Saved clinical quartile curves and clinical_comparison.json.")
    except Exception as exc:
        raise RuntimeError(f"Could not draw the clinical model graphs: {exc}") from exc


if __name__ == "__main__":
    main()
