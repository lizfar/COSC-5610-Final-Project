"""Cox model whose risk score uses age, AML type, and chromosome risk."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from config import FAB_LEVELS, N_SPLITS, RESULTS_DIR, RISK_LEVELS, SEED
from modeling.metrics import concordance
from preprocessing.logutil import step

# M2 is the reference AML type. Favorable is the reference chromosome-risk group.
FAB_COLUMNS = [f"fab_{level}" for level in FAB_LEVELS if level != "M2"] + ["fab_UNKNOWN"]
RISK_COLUMNS = [f"risk_{level}" for level in RISK_LEVELS if level != "FAVORABLE"]
CLINICAL_COLUMNS = ["age_per_10_years"] + FAB_COLUMNS + RISK_COLUMNS


def clinical_matrix(patients):
    """One row of numbers the Cox model can read. Age is in 10-year steps."""
    frame = pd.DataFrame(index=patients.index)
    frame["age_per_10_years"] = patients["age_years"].to_numpy(dtype=float) / 10.0
    fab = patients["fab"].astype(str).to_numpy()
    risk = patients["cytogenetic_risk"].astype(str).to_numpy()
    for level in FAB_LEVELS:
        if level == "M2":
            continue
        frame[f"fab_{level}"] = (fab == level).astype(float)
    frame["fab_UNKNOWN"] = (fab == "UNKNOWN").astype(float)
    for level in RISK_LEVELS:
        if level == "FAVORABLE":
            continue
        frame[f"risk_{level}"] = (risk == level).astype(float)
    return frame.loc[:, CLINICAL_COLUMNS]


def _outcome(patients):
    return Surv.from_arrays(patients["event"].to_numpy().astype(bool), patients["os_days"].to_numpy(dtype=float))


def fit_clinical_cox(patients):
    features = clinical_matrix(patients)
    model = CoxPHSurvivalAnalysis(alpha=0.0)
    model.fit(features.to_numpy(dtype=float), _outcome(patients))
    return model, features.columns.tolist()


def cross_validate_clinical(patients):
    features = clinical_matrix(patients).to_numpy(dtype=float)
    time = patients["os_days"].to_numpy(dtype=float)
    event = patients["event"].to_numpy().astype(bool)
    out_of_fold = np.full(len(patients), np.nan)
    train_scores = []
    test_scores = []
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for train_index, test_index in splitter.split(features, event):
        model = CoxPHSurvivalAnalysis(alpha=0.0)
        model.fit(features[train_index], Surv.from_arrays(event[train_index], time[train_index]))
        train_risk = model.predict(features[train_index])
        test_risk = model.predict(features[test_index])
        out_of_fold[test_index] = test_risk
        train_scores.append(concordance(time[train_index], event[train_index], train_risk))
        test_scores.append(concordance(time[test_index], event[test_index], test_risk))
    return {
        "train_cindex": float(np.mean(train_scores)),
        "cv_cindex": float(np.mean(test_scores)),
        "cv_cindex_std": float(np.std(test_scores)),
        "oof_cindex": concordance(time, event, out_of_fold),
        "oof_risk": out_of_fold,
    }


def hazard_table(model, columns):
    rows = []
    for name, coefficient in zip(columns, model.coef_):
        rows.append(
            {
                "feature": name,
                "log_hazard": float(coefficient),
                "hazard_ratio": float(np.exp(coefficient)),
            }
        )
    return pd.DataFrame(rows)


def run_clinical_model(beat_patients, tcga_patients, target_patients):
    """Fit the adult clinical model, score TCGA, and fit the pediatric clinical model."""
    try:
        step("Fitting the clinical Cox model: age, AML type, and chromosome risk.")
        beat_scores = cross_validate_clinical(beat_patients)
        model, columns = fit_clinical_cox(beat_patients)
        tcga_risk = model.predict(clinical_matrix(tcga_patients).to_numpy(dtype=float))
        tcga_cindex = concordance(
            tcga_patients["os_days"].to_numpy(dtype=float),
            tcga_patients["event"].to_numpy().astype(bool),
            tcga_risk,
        )
        target_scores = cross_validate_clinical(target_patients)
        target_model, _target_columns = fit_clinical_cox(target_patients)
        effects = hazard_table(model, columns)
        target_effects = hazard_table(target_model, columns)
        effects.insert(0, "cohort", "beat")
        target_effects.insert(0, "cohort", "target")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        pd.concat([effects, target_effects], ignore_index=True).to_csv(
            RESULTS_DIR / "clinical_hazard_ratios.csv", index=False, encoding="utf-8"
        )
        lines = [
            "Clinical prognosis model",
            "",
            "The risk score uses three inputs: age, AML type, and chromosome risk.",
            "AML type is compared with M2. Chromosome risk is compared with favorable.",
            "A hazard ratio above 1 means higher risk of dying sooner.",
            "",
            (
                f"Beat AML: training concordance {beat_scores['train_cindex']:.3f}, "
                f"cross-validation {beat_scores['cv_cindex']:.3f} "
                f"(sd {beat_scores['cv_cindex_std']:.3f})."
            ),
            f"TCGA, scored once: concordance {tcga_cindex:.3f}.",
            (
                f"TARGET: training concordance {target_scores['train_cindex']:.3f}, "
                f"cross-validation {target_scores['cv_cindex']:.3f} "
                f"(sd {target_scores['cv_cindex_std']:.3f})."
            ),
            "",
            "Beat AML hazard ratios",
        ]
        for _, row in effects.iterrows():
            lines.append(f"{row['feature']}: {row['hazard_ratio']:.2f}")
        lines.append("")
        lines.append("TARGET hazard ratios")
        for _, row in target_effects.iterrows():
            lines.append(f"{row['feature']}: {row['hazard_ratio']:.2f}")
        path = RESULTS_DIR / "clinical_model_report.txt"
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        step(f"Clinical model report written to {path.name}.")
        return {
            "beat": beat_scores,
            "tcga_cindex": tcga_cindex,
            "target": target_scores,
            "beat_effects": effects,
            "target_effects": target_effects,
        }
    except Exception as exc:
        raise RuntimeError(f"Clinical model failed: {exc}") from exc
