"""Train and check the AML prognosis models."""

import traceback

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from config import N_SPLITS, RESULTS_DIR, SEED
from modeling.audit import audit_cohorts
from modeling.data import analysis_mask, literature_genes_present, load_cohort
from modeling.evaluate import (
    SURVIVAL_MODELS,
    assert_metrics_are_sane,
    cross_validate_binary,
    cross_validate_survival,
    fit_and_apply,
    judge_fit,
    summarize_survival,
)
from modeling.metrics import binary_scores, concordance
from preprocessing.logutil import fail, ok, step


def main():
    try:
        step("Starting prognosis model training.")
        assert_metrics_are_sane()
        loaded = {name: load_cohort(name) for name in ("beat", "tcga", "target")}
        warnings = audit_cohorts(loaded)
        prepared = {}
        for name, (patients, genes) in loaded.items():
            keep = analysis_mask(patients)
            prepared[name] = (patients.loc[keep].copy(), genes.loc[patients.index[keep]].copy())
            step(f"{name} analysis set: {int(keep.sum())} of {len(patients)} patients have age and survival.")
        beat_patients, beat_genes = prepared["beat"]
        tcga_patients, tcga_genes = prepared["tcga"]
        target_patients, target_genes = prepared["target"]
        adult_genes = sorted(set(beat_genes.columns) & set(tcga_genes.columns))
        target_allowed = list(target_genes.columns)
        step(
            f"Adult models can use {len(adult_genes)} genes present in both Beat AML and TCGA. "
            f"Literature genes in that overlap: {literature_genes_present(beat_genes)}."
        )

        beat_oof, beat_rows = cross_validate_survival(beat_patients, beat_genes, adult_genes, "beat")
        beat_summary = summarize_survival(beat_rows, beat_oof, beat_patients)
        external_rows = []
        external_risks = {}
        for model_name in SURVIVAL_MODELS:
            step(f"Fitting {model_name} on all Beat AML patients and scoring TCGA.")
            risk, _chosen = fit_and_apply(
                beat_patients, beat_genes, tcga_patients, tcga_genes, adult_genes, model_name
            )
            external_risks[model_name] = risk
            external_rows.append(
                {
                    "model": model_name,
                    "tcga_cindex": concordance(
                        tcga_patients["os_days"], tcga_patients["event"].astype(bool), risk
                    ),
                }
            )
            step(f"TCGA concordance for {model_name}: {external_rows[-1]['tcga_cindex']:.3f}.")

        target_oof, target_rows = cross_validate_survival(
            target_patients, target_genes, target_allowed, "target"
        )
        target_summary = summarize_survival(target_rows, target_oof, target_patients)

        binary_rows = []
        binary_rows.extend(cross_validate_binary(beat_patients, beat_genes, adult_genes, "beat"))
        binary_rows.extend(cross_validate_binary(target_patients, target_genes, target_allowed, "target"))
        binary_rows.append(_external_binary(beat_patients, beat_genes, tcga_patients, tcga_genes, adult_genes))

        _save_quartile_plot(
            beat_patients, beat_oof["cox_full"], RESULTS_DIR / "beat_cox_risk_quartiles.png",
            "Beat AML cross-validated Cox model",
        )
        _save_quartile_plot(
            tcga_patients, external_risks["cox_full"], RESULTS_DIR / "tcga_cox_risk_quartiles.png",
            "TCGA patients scored by the Beat AML Cox model",
        )

        _write_outputs(beat_summary, external_rows, target_summary, beat_rows, target_rows, binary_rows, warnings)
        ok("Model training and checks finished.")
    except Exception as exc:
        fail(f"Model training stopped: {exc}")
        traceback.print_exc()
        raise


def _external_binary(beat_patients, beat_genes, tcga_patients, tcga_genes, allowed_genes):
    from modeling.features import DesignMatrix, choose_genes
    from sklearn.linear_model import LogisticRegression

    beat_known = beat_patients["os_2yr_death"].notna()
    tcga_known = tcga_patients["os_2yr_death"].notna()
    beat_subset = beat_patients.loc[beat_known]
    tcga_subset = tcga_patients.loc[tcga_known]
    chosen = choose_genes(
        beat_genes.loc[beat_subset.index],
        beat_subset["os_days"].to_numpy(),
        beat_subset["event"].to_numpy(),
        allowed_genes,
    )
    design = DesignMatrix(use_clinical=True, genes=chosen)
    train_x = design.fit_transform(beat_subset, beat_genes.loc[beat_subset.index])
    test_x = design.transform(tcga_subset, tcga_genes.loc[tcga_subset.index])
    classifier = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)
    labels = beat_subset["os_2yr_death"].to_numpy(dtype=int)
    classifier.fit(train_x, labels)
    probability = classifier.predict_proba(test_x)[:, 1]
    scores = binary_scores(tcga_subset["os_2yr_death"].to_numpy(dtype=int), probability)
    scores.update({"cohort": "tcga_external", "fold": "external", "model": "logistic_2yr"})
    step(
        f"TCGA 2-year ROC-AUC {scores['roc_auc']:.3f}, "
        f"precision {scores['precision']:.3f}, recall {scores['recall']:.3f}."
    )
    return scores


def _save_quartile_plot(patients, risk, path, title):
    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        risk = np.asarray(risk, dtype=float)
        usable = np.isfinite(risk)
        groups = pd.Series(
            pd.qcut(risk[usable], 4, labels=["Q1 lowest risk", "Q2", "Q3", "Q4 highest risk"], duplicates="drop")
        )
        time = patients["os_days"].to_numpy(dtype=float)[usable]
        event = patients["event"].to_numpy().astype(bool)[usable]
        plt.figure(figsize=(7, 5))
        for label in groups.cat.categories:
            mask = np.asarray(groups == label)
            curve_time, curve_surv = _kaplan_meier(time[mask], event[mask])
            plt.step(curve_time, curve_surv, where="post", label=f"{label} (n={int(mask.sum())})")
        plt.xlabel("Days from diagnosis")
        plt.ylabel("Estimated chance of still being alive")
        plt.title(title)
        plt.legend()
        plt.tight_layout()
        plt.savefig(path, dpi=120)
        plt.close()
        step(f"Saved {path.name}.")
    except Exception as exc:
        fail(f"Could not save {path.name}: {exc}")


def _kaplan_meier(time, event):
    order = np.argsort(time)
    time = np.asarray(time, dtype=float)[order]
    event = np.asarray(event).astype(bool)[order]
    survival = 1.0
    curve_time = [0.0]
    curve_surv = [1.0]
    index = 0
    while index < time.size:
        end = index + 1
        while end < time.size and time[end] == time[index]:
            end += 1
        at_risk = time.size - index
        deaths = int(event[index:end].sum())
        if at_risk and deaths:
            survival *= 1 - deaths / at_risk
            curve_time.append(float(time[index]))
            curve_surv.append(survival)
        index = end
    return curve_time, curve_surv


def _write_outputs(beat_summary, external_rows, target_summary, beat_rows, target_rows, binary_rows, warnings):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    survival_frame = pd.DataFrame(beat_summary).merge(pd.DataFrame(external_rows), on="model", how="left")
    target_frame = pd.DataFrame(target_summary)
    pd.DataFrame(beat_rows + target_rows).to_csv(RESULTS_DIR / "survival_folds.csv", index=False, encoding="utf-8")
    survival_frame.to_csv(RESULTS_DIR / "beat_summary.csv", index=False, encoding="utf-8")
    target_frame.to_csv(RESULTS_DIR / "target_summary.csv", index=False, encoding="utf-8")
    pd.DataFrame(binary_rows).to_csv(RESULTS_DIR / "binary_metrics.csv", index=False, encoding="utf-8")

    age_row = survival_frame.loc[survival_frame["model"] == "cox_age"].iloc[0]
    lines = [
        "AML prognosis model results",
        "",
        "Adult models were trained on Beat AML with 5-fold cross-validation.",
        "TCGA was scored once, after the Beat model was finished.",
        "TARGET was trained and cross-validated on its own.",
        f"Cross-validation uses {N_SPLITS} folds. Gene choice and scaling happen inside each training fold.",
        "",
        "Beat AML cross-validation and TCGA external concordance",
    ]
    for _, row in survival_frame.iterrows():
        notes = judge_fit(row["train_cindex"], row["cv_cindex"], row["tcga_cindex"], age_row["cv_cindex"] if row["model"] != "cox_age" else None)
        lines.append(
            f"{row['model']}: training {row['train_cindex']:.3f}, "
            f"cross-validation {row['cv_cindex']:.3f} (sd {row['cv_cindex_std']:.3f}), "
            f"out-of-fold {row['oof_cindex']:.3f}, TCGA {row['tcga_cindex']:.3f}."
        )
        for note in notes:
            lines.append(f"  - {note}")
    lines.append("")
    lines.append("TARGET cross-validation")
    target_age = target_frame.loc[target_frame["model"] == "cox_age"].iloc[0]
    for _, row in target_frame.iterrows():
        notes = judge_fit(
            row["train_cindex"],
            row["cv_cindex"],
            None,
            target_age["cv_cindex"] if row["model"] != "cox_age" else None,
        )
        lines.append(
            f"{row['model']}: training {row['train_cindex']:.3f}, "
            f"cross-validation {row['cv_cindex']:.3f} (sd {row['cv_cindex_std']:.3f}), "
            f"out-of-fold {row['oof_cindex']:.3f}."
        )
        for note in notes:
            lines.append(f"  - {note}")
    lines.append("")
    lines.append("2-year yes-or-no results")
    for row in binary_rows:
        if row.get("fold") not in {"out_of_fold", "external"}:
            continue
        lines.append(
            f"{row['cohort']} {row['model']}: ROC-AUC {row['roc_auc']:.3f}, "
            f"precision {row['precision']:.3f}, recall {row['recall']:.3f}, "
            f"confusion matrix {row['confusion_matrix']}."
        )
        if "baseline_precision_if_always_death" in row:
            lines.append(
                "  - predicting death for every person would have precision "
                f"{row['baseline_precision_if_always_death']:.3f}"
            )
    if warnings:
        lines.append("")
        lines.append("Data warnings carried into the model report")
        lines.extend(warnings)
    path = RESULTS_DIR / "model_report.txt"
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + "\n")
    step(f"Model report written to {path}.")
    ok(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
