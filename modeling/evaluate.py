"""Fit the prognosis models inside cross-validation and on the external adult test."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from config import (
    LOGISTIC_C,
    N_SPLITS,
    OVERFIT_CINDEX_GAP,
    RESULTS_DIR,
    RIDGE_ALPHA,
    RSF_MAX_DEPTH,
    RSF_MIN_SAMPLES_LEAF,
    RSF_TREES,
    SEED,
)
from modeling.deepsurv import DeepSurv, cox_loss_and_gradient
from modeling.features import DesignMatrix, choose_genes
from modeling.metrics import binary_scores, concordance
from preprocessing.logutil import fail, ok, step, warn


SURVIVAL_MODELS = ["cox_age", "cox_clinical", "cox_full", "rsf_full", "deepsurv_full"]


def assert_metrics_are_sane():
    time = np.array([1, 2, 3, 4, 5], dtype=float)
    event = np.ones(5, dtype=bool)
    perfect = concordance(time, event, -time)
    reversed_score = concordance(time, event, time)
    if perfect < 0.99 or reversed_score > 0.01:
        raise RuntimeError(f"Concordance check failed: perfect={perfect}, reversed={reversed_score}.")
    risk = np.array([0.2, -0.4, 0.1, 0.7], dtype=float)
    sample_time = np.array([5, 8, 3, 9], dtype=float)
    sample_event = np.array([1, 0, 1, 1], dtype=bool)
    base, analytic = cox_loss_and_gradient(risk, sample_time, sample_event)
    numeric = np.zeros_like(risk)
    step_size = 1e-5
    for index in range(risk.size):
        moved = risk.copy()
        moved[index] += step_size
        moved_loss, _ = cox_loss_and_gradient(moved, sample_time, sample_event)
        numeric[index] = (moved_loss - base) / step_size
    if not np.allclose(numeric, analytic, atol=1e-3):
        raise RuntimeError(f"Cox gradient check failed: numeric={numeric}, analytic={analytic}.")
    ok("Concordance and Cox-loss checks passed.")


def cross_validate_survival(patients, genes, allowed_genes, cohort_name, use_deepsurv=True):
    """Out-of-fold risks. Gene choice is repeated inside every training fold."""
    try:
        step(f"Cross-validating survival models for {cohort_name}.")
        time = patients["os_days"].to_numpy(dtype=float)
        event = patients["event"].to_numpy().astype(bool)
        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        model_names = [name for name in SURVIVAL_MODELS if use_deepsurv or name != "deepsurv_full"]
        out_of_fold = {name: np.full(len(patients), np.nan) for name in model_names}
        rows = []
        for fold, (train_index, test_index) in enumerate(splitter.split(np.zeros(len(patients)), event), start=1):
            step(f"{cohort_name} fold {fold} of {N_SPLITS}.")
            fold_rows = _fit_fold(
                patients, genes, allowed_genes, train_index, test_index, model_names, fold, cohort_name
            )
            for name, train_score, test_score, test_risk in fold_rows:
                out_of_fold[name][test_index] = test_risk
                rows.append(
                    {
                        "cohort": cohort_name,
                        "model": name,
                        "fold": fold,
                        "train_cindex": train_score,
                        "test_cindex": test_score,
                        "n_test": int(len(test_index)),
                    }
                )
        return out_of_fold, rows
    except Exception as exc:
        raise RuntimeError(f"Cross-validation failed for {cohort_name}: {exc}") from exc


def fit_and_apply(train_patients, train_genes, test_patients, test_genes, allowed_genes, model_name):
    """Fit on one whole cohort and score another cohort."""
    try:
        chosen = _genes_for_model(model_name, train_genes, train_patients, allowed_genes)
        design = _design_for_model(model_name, chosen)
        train_x = design.fit_transform(train_patients, train_genes)
        test_x = design.transform(test_patients, test_genes)
        model = _new_model(model_name, SEED)
        if model_name == "deepsurv_full":
            inner_train, inner_val = _inner_split(train_patients["event"].to_numpy().astype(bool))
            model.fit(
                train_x[inner_train],
                train_patients["os_days"].to_numpy()[inner_train],
                train_patients["event"].to_numpy().astype(bool)[inner_train],
                train_x[inner_val],
                train_patients["os_days"].to_numpy()[inner_val],
                train_patients["event"].to_numpy().astype(bool)[inner_val],
            )
        else:
            _fit_survival_model(model, train_x, train_patients)
        return model.predict(test_x), chosen
    except Exception as exc:
        raise RuntimeError(f"External {model_name} fit failed: {exc}") from exc


def cross_validate_binary(patients, genes, allowed_genes, cohort_name):
    """2-year yes-or-no model. Patients censored before 2 years are not in this task."""
    try:
        known = patients["os_2yr_death"].notna().to_numpy()
        step(f"{cohort_name} 2-year model uses {int(known.sum())} of {len(patients)} patients.")
        subset = patients.loc[known].copy()
        gene_subset = genes.loc[subset.index]
        labels = subset["os_2yr_death"].to_numpy(dtype=int)
        if len(np.unique(labels)) < 2:
            warn(f"{cohort_name} 2-year label has only one class. The classifier was not fit.")
            return []
        splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        out_of_fold = np.full(len(subset), np.nan)
        rows = []
        for fold, (train_index, test_index) in enumerate(splitter.split(np.zeros(len(subset)), labels), start=1):
            chosen = choose_genes(
                gene_subset.iloc[train_index],
                subset["os_days"].to_numpy()[train_index],
                subset["event"].to_numpy()[train_index],
                allowed_genes,
            )
            design = DesignMatrix(use_clinical=True, genes=chosen)
            train_x = design.fit_transform(subset.iloc[train_index], gene_subset.iloc[train_index])
            test_x = design.transform(subset.iloc[test_index], gene_subset.iloc[test_index])
            classifier = LogisticRegression(
                C=LOGISTIC_C, max_iter=1000, class_weight="balanced", random_state=SEED
            )
            classifier.fit(train_x, labels[train_index])
            probability = classifier.predict_proba(test_x)[:, 1]
            out_of_fold[test_index] = probability
            scores = binary_scores(labels[test_index], probability)
            scores.update({"cohort": cohort_name, "fold": fold, "model": "logistic_2yr"})
            rows.append(scores)
        overall = binary_scores(labels, out_of_fold)
        overall.update({"cohort": cohort_name, "fold": "out_of_fold", "model": "logistic_2yr"})
        prevalence = float(labels.mean())
        overall["baseline_precision_if_always_death"] = prevalence
        rows.append(overall)
        return rows
    except Exception as exc:
        raise RuntimeError(f"2-year model failed for {cohort_name}: {exc}") from exc


def judge_fit(train_cindex, cv_cindex, external_cindex, age_cv_cindex):
    notes = []
    if np.isfinite(train_cindex) and np.isfinite(cv_cindex) and train_cindex - cv_cindex > OVERFIT_CINDEX_GAP:
        notes.append(
            f"overfit: training concordance {train_cindex:.3f} is higher than "
            f"cross-validation {cv_cindex:.3f} by more than {OVERFIT_CINDEX_GAP:.2f}"
        )
    if np.isfinite(cv_cindex) and cv_cindex < 0.55:
        notes.append(f"weak signal: cross-validation concordance is {cv_cindex:.3f}, close to 0.50")
    if (
        external_cindex is not None
        and np.isfinite(external_cindex)
        and np.isfinite(cv_cindex)
        and cv_cindex - external_cindex > OVERFIT_CINDEX_GAP
    ):
        notes.append(
            f"the cross-validation score {cv_cindex:.3f} drops to {external_cindex:.3f} on the external test"
        )
    if age_cv_cindex is not None and np.isfinite(cv_cindex) and cv_cindex < age_cv_cindex + 0.01:
        notes.append(
            f"does not improve on age alone ({age_cv_cindex:.3f} versus {cv_cindex:.3f})"
        )
    if not notes:
        notes.append("no large gap between training, cross-validation, and the comparison with age")
    return notes


def summarize_survival(fold_rows, out_of_fold, patients):
    time = patients["os_days"].to_numpy(dtype=float)
    event = patients["event"].to_numpy().astype(bool)
    summary = []
    frame = pd.DataFrame(fold_rows)
    for model_name, model_rows in frame.groupby("model"):
        risk = out_of_fold[model_name]
        summary.append(
            {
                "model": model_name,
                "cv_cindex": float(np.nanmean(model_rows["test_cindex"])),
                "cv_cindex_std": float(np.nanstd(model_rows["test_cindex"])),
                "train_cindex": float(np.nanmean(model_rows["train_cindex"])),
                "oof_cindex": concordance(time, event, risk),
            }
        )
    return summary


def _fit_fold(patients, genes, allowed_genes, train_index, test_index, model_names, fold, cohort_name):
    train_patients = patients.iloc[train_index]
    test_patients = patients.iloc[test_index]
    train_genes = genes.iloc[train_index]
    test_genes = genes.iloc[test_index]
    chosen = choose_genes(
        train_genes,
        train_patients["os_days"].to_numpy(),
        train_patients["event"].to_numpy(),
        allowed_genes,
    )
    results = []
    for model_name in model_names:
        design = _design_for_model(model_name, chosen)
        train_x = design.fit_transform(train_patients, train_genes)
        test_x = design.transform(test_patients, test_genes)
        model = _new_model(model_name, SEED + fold)
        try:
            if model_name == "deepsurv_full":
                inner_train, inner_val = _inner_split(train_patients["event"].to_numpy().astype(bool))
                model.fit(
                    train_x[inner_train],
                    train_patients["os_days"].to_numpy()[inner_train],
                    train_patients["event"].to_numpy().astype(bool)[inner_train],
                    train_x[inner_val],
                    train_patients["os_days"].to_numpy()[inner_val],
                    train_patients["event"].to_numpy().astype(bool)[inner_val],
                )
            else:
                _fit_survival_model(model, train_x, train_patients)
            train_risk = model.predict(train_x)
            test_risk = model.predict(test_x)
            train_score = concordance(
                train_patients["os_days"], train_patients["event"].astype(bool), train_risk
            )
            test_score = concordance(
                test_patients["os_days"], test_patients["event"].astype(bool), test_risk
            )
        except Exception as exc:
            fail(f"{cohort_name} fold {fold} {model_name} failed: {exc}")
            train_score = np.nan
            test_score = np.nan
            test_risk = np.full(len(test_index), np.nan)
        results.append((model_name, train_score, test_score, test_risk))
        step(
            f"{cohort_name} fold {fold} {model_name}: "
            f"train {train_score:.3f}, test {test_score:.3f}."
        )
    return results


def _genes_for_model(model_name, gene_frame, patients, allowed_genes):
    if model_name in {"cox_age", "cox_clinical"}:
        return []
    return choose_genes(
        gene_frame, patients["os_days"].to_numpy(), patients["event"].to_numpy(), allowed_genes
    )


def _design_for_model(model_name, genes):
    if model_name == "cox_age":
        return DesignMatrix(use_clinical=False, genes=[])
    if model_name == "cox_clinical":
        return DesignMatrix(use_clinical=True, genes=[])
    return DesignMatrix(use_clinical=True, genes=genes)


def _new_model(model_name, random_state):
    if model_name.startswith("cox"):
        return CoxPHSurvivalAnalysis(alpha=RIDGE_ALPHA)
    if model_name == "rsf_full":
        return RandomSurvivalForest(
            n_estimators=RSF_TREES,
            min_samples_leaf=RSF_MIN_SAMPLES_LEAF,
            max_depth=RSF_MAX_DEPTH,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state,
        )
    if model_name == "deepsurv_full":
        return DeepSurv(random_state=random_state)
    raise KeyError(model_name)


def _fit_survival_model(model, features, patients):
    outcome = Surv.from_arrays(
        patients["event"].to_numpy().astype(bool),
        patients["os_days"].to_numpy(dtype=float),
    )
    model.fit(features, outcome)


def _inner_split(event):
    index = np.arange(event.size)
    train_index, val_index = train_test_split(
        index, test_size=0.2, stratify=event, random_state=SEED
    )
    return train_index, val_index


def ranked_gene_frame(reference, query=None):
    """Percentiles from the reference cohort, so a study with a different scale can still be compared."""
    reference_values = reference.to_numpy(dtype=float)
    reference_sorted = np.sort(reference_values, axis=0)
    count = reference_sorted.shape[0]

    def _percentiles(frame):
        values = frame.to_numpy(dtype=float)
        ranked = np.empty_like(values, dtype=float)
        for column in range(values.shape[1]):
            ranked[:, column] = np.searchsorted(
                reference_sorted[:, column], values[:, column], side="right"
            ) / count
        return pd.DataFrame(ranked, index=frame.index, columns=frame.columns)

    if query is None:
        return _percentiles(reference)
    return _percentiles(reference), _percentiles(query)
