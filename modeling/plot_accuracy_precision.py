"""Accuracy and precision of the Beat Cox model at 2 years."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from config import RESULTS_DIR
from modeling.data import analysis_mask, load_cohort
from modeling.evaluate import _design_for_model, _fit_survival_model, _new_model
from modeling.features import choose_genes
from modeling.plot_predicted_vs_actual import out_of_fold_survival
from preprocessing.logutil import ok, step

DAY = 730


def save_metric_chart(model_values, baseline_values, title, path):
    labels = ["Accuracy", "Precision", "Sensitivity", "F1 score"]
    positions = np.arange(len(labels))
    width = 0.36
    plt.figure(figsize=(8.4, 4.8))
    plt.bar(positions - width / 2, model_values, width, color="#1b4f72", label="Cox model")
    plt.bar(positions + width / 2, baseline_values, width, color="#b0b7c3", label="Always predict death")
    for index, value in enumerate(model_values):
        plt.text(positions[index] - width / 2, value + 1.5, f"{value:.1f}%", ha="center", fontsize=10)
    for index, value in enumerate(baseline_values):
        plt.text(positions[index] + width / 2, value + 1.5, f"{value:.1f}%", ha="center", fontsize=10)
    plt.xticks(positions, labels)
    plt.ylabel("Percent")
    plt.ylim(0, 112)
    plt.title(title)
    plt.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(path, dpi=140)
    plt.close()


def scores_from_chance(chance_alive, died):
    predicted_death = (chance_alive < 0.5).astype(int)
    true_positive = int(((predicted_death == 1) & (died == 1)).sum())
    false_positive = int(((predicted_death == 1) & (died == 0)).sum())
    true_negative = int(((predicted_death == 0) & (died == 0)).sum())
    false_negative = int(((predicted_death == 0) & (died == 1)).sum())
    total = true_positive + false_positive + true_negative + false_negative
    precision = true_positive / (true_positive + false_positive)
    sensitivity = true_positive / (true_positive + false_negative)
    accuracy = (true_positive + true_negative) / total
    f1_score = 2 * precision * sensitivity / (precision + sensitivity)
    death_rate = float(died.mean())
    baseline_precision = death_rate
    baseline_accuracy = max(death_rate, 1 - death_rate)
    baseline_f1 = 2 * baseline_precision / (baseline_precision + 1)
    return {
        "total": total,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "model": [accuracy * 100, precision * 100, sensitivity * 100, f1_score * 100],
        "baseline": [baseline_accuracy * 100, baseline_precision * 100, 100.0, baseline_f1 * 100],
    }


def main():
    try:
        step("Scoring the Beat Cox model as a 2-year yes-or-no prediction.")
        patients, genes = load_cohort("beat")
        _other, other_genes = load_cohort("tcga")
        keep = analysis_mask(patients)
        patients = patients.loc[keep].copy()
        genes = genes.loc[patients.index].copy()
        allowed = sorted(set(genes.columns) & set(other_genes.columns))
        grid, _risk, predicted, _time, _event = out_of_fold_survival(patients, genes, allowed)
        known = patients["os_2yr_death"].notna().to_numpy()
        nearest = int(np.argmin(np.abs(grid - DAY)))
        chance_alive = predicted[known, nearest]
        died = patients["os_2yr_death"].to_numpy()[known].astype(int)
        beat_scores = scores_from_chance(chance_alive, died)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        beat_path = RESULTS_DIR / "beat_cox_classification_metrics.png"
        save_metric_chart(
            beat_scores["model"],
            beat_scores["baseline"],
            "Beat AML Cox model at 2 years",
            beat_path,
        )
        step(
            f"Beat known 2-year outcomes: {beat_scores['total']}. "
            f"True positive {beat_scores['true_positive']}, false positive {beat_scores['false_positive']}, "
            f"true negative {beat_scores['true_negative']}, false negative {beat_scores['false_negative']}."
        )
        tcga_patients, tcga_genes = load_cohort("tcga")
        tcga_keep = analysis_mask(tcga_patients)
        tcga_patients = tcga_patients.loc[tcga_keep].copy()
        tcga_genes = tcga_genes.loc[tcga_patients.index].copy()
        chosen = choose_genes(genes, patients["os_days"].to_numpy(), patients["event"].to_numpy(), allowed)
        design = _design_for_model("cox_full", chosen)
        train_x = design.fit_transform(patients, genes)
        test_x = design.transform(tcga_patients, tcga_genes)
        model = _new_model("cox_full", 42)
        _fit_survival_model(model, train_x, patients)
        tcga_known = tcga_patients["os_2yr_death"].notna().to_numpy()
        survival_functions = model.predict_survival_function(test_x[tcga_known])
        tcga_chance = np.array([survival_function(DAY) for survival_function in survival_functions], dtype=float)
        tcga_died = tcga_patients["os_2yr_death"].to_numpy()[tcga_known].astype(int)
        tcga_scores = scores_from_chance(tcga_chance, tcga_died)
        tcga_path = RESULTS_DIR / "tcga_cox_classification_metrics.png"
        save_metric_chart(
            tcga_scores["model"],
            tcga_scores["baseline"],
            "TCGA scored by the Beat AML Cox model at 2 years",
            tcga_path,
        )
        step(
            f"TCGA known 2-year outcomes: {tcga_scores['total']}. "
            f"True positive {tcga_scores['true_positive']}, false positive {tcga_scores['false_positive']}, "
            f"true negative {tcga_scores['true_negative']}, false negative {tcga_scores['false_negative']}."
        )
        ok(
            f"TCGA accuracy {tcga_scores['model'][0]:.1f}%. "
            f"Precision {tcga_scores['model'][1]:.1f}%. "
            f"Sensitivity {tcga_scores['model'][2]:.1f}%. "
            f"F1 {tcga_scores['model'][3]:.1f}%. Saved {tcga_path.name}."
        )
    except Exception as exc:
        raise RuntimeError(f"Could not draw the accuracy and precision graph: {exc}") from exc


if __name__ == "__main__":
    main()
