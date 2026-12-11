"""One graph of the Cox model we kept: age, AML type, and chromosome risk."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import RESULTS_DIR
from modeling.clinical_model import cross_validate_clinical
from modeling.data import analysis_mask, load_cohort
from modeling.plot_clinical import quartile_curves
from preprocessing.logutil import ok, step


def main():
    try:
        step("Drawing the Beat AML result for the Cox model we kept.")
        patients, _genes = load_cohort("beat")
        patients = patients.loc[analysis_mask(patients)].copy()
        scores = cross_validate_clinical(patients)
        curves = quartile_curves(patients, scores["oof_risk"])
        colors = ["#1b4f72", "#148f77", "#d68910", "#922b21"]
        plt.figure(figsize=(8.2, 5.2))
        for color, series in zip(colors, curves):
            plt.step(
                series["time"],
                series["survival"],
                where="post",
                color=color,
                linewidth=2,
                label=f"{series['label']} (n={series['n']})",
            )
        plt.xlabel("Days from diagnosis")
        plt.ylabel("Chance of still being alive")
        plt.title("Cox model trained on Beat AML\nAge, AML type, and chromosome risk")
        plt.ylim(0, 1.02)
        plt.legend(frameon=False, title="Risk score group")
        plt.tight_layout()
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "the_model_beat_aml.png"
        plt.savefig(path, dpi=160)
        plt.close()
        ok(
            f"Saved {path.name}. Cross-validated concordance {scores['cv_cindex']:.3f}. "
            f"Patients scored: {len(patients)}."
        )
    except Exception as exc:
        raise RuntimeError(f"Could not draw the model result: {exc}") from exc


if __name__ == "__main__":
    main()
