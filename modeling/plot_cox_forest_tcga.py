"""One bar chart: Cox vs random forest on Beat AML and on TCGA."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sksurv.ensemble import RandomSurvivalForest
from sksurv.linear_model import CoxPHSurvivalAnalysis
from sksurv.util import Surv

from config import N_SPLITS, RESULTS_DIR, RSF_MAX_DEPTH, RSF_MIN_SAMPLES_LEAF, RSF_TREES, SEED
from modeling.clinical_model import clinical_matrix
from modeling.data import analysis_mask, load_cohort
from modeling.metrics import concordance
from preprocessing.logutil import ok, step


def prepare(name):
    patients, _genes = load_cohort(name)
    return patients.loc[analysis_mask(patients)].copy()


def cross_validated_score(features, time, event, kind):
    scores = []
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (train_index, test_index) in enumerate(splitter.split(features, event), start=1):
        model = new_model(kind, SEED + fold)
        model.fit(features[train_index], Surv.from_arrays(event[train_index], time[train_index]))
        scores.append(concordance(time[test_index], event[test_index], model.predict(features[test_index])))
    return float(np.mean(scores))


def external_score(train_features, train_time, train_event, test_features, test_time, test_event, kind):
    model = new_model(kind, SEED)
    model.fit(train_features, Surv.from_arrays(train_event, train_time))
    return float(concordance(test_time, test_event, model.predict(test_features)))


def new_model(kind, random_state):
    if kind == "cox":
        return CoxPHSurvivalAnalysis(alpha=0.0)
    return RandomSurvivalForest(
        n_estimators=RSF_TREES,
        min_samples_leaf=RSF_MIN_SAMPLES_LEAF,
        max_depth=RSF_MAX_DEPTH,
        max_features="sqrt",
        n_jobs=-1,
        random_state=random_state,
    )


def arrays(patients):
    return (
        clinical_matrix(patients).to_numpy(dtype=float),
        patients["os_days"].to_numpy(dtype=float),
        patients["event"].to_numpy().astype(bool),
    )


def main():
    try:
        step("Scoring the Cox model and the random forest on Beat AML and on TCGA.")
        beat = prepare("beat")
        tcga = prepare("tcga")
        beat_x, beat_time, beat_event = arrays(beat)
        tcga_x, tcga_time, tcga_event = arrays(tcga)
        cox_beat = cross_validated_score(beat_x, beat_time, beat_event, "cox")
        forest_beat = cross_validated_score(beat_x, beat_time, beat_event, "forest")
        cox_tcga = external_score(beat_x, beat_time, beat_event, tcga_x, tcga_time, tcga_event, "cox")
        forest_tcga = external_score(beat_x, beat_time, beat_event, tcga_x, tcga_time, tcga_event, "forest")
        labels = ["Beat AML\n(cross-validation)", "TCGA\n(seen once)"]
        cox_values = [cox_beat, cox_tcga]
        forest_values = [forest_beat, forest_tcga]
        positions = np.arange(len(labels))
        width = 0.36
        plt.figure(figsize=(8.0, 5.0))
        cox_bars = plt.bar(positions - width / 2, cox_values, width, color="#1b4f72", label="Cox model")
        forest_bars = plt.bar(positions + width / 2, forest_values, width, color="#148f77", label="Random forest")
        for bars in (cox_bars, forest_bars):
            for bar in bars:
                height = bar.get_height()
                plt.text(bar.get_x() + bar.get_width() / 2, height + 0.012, f"{height:.3f}", ha="center", fontsize=11)
        plt.axhline(0.5, color="#888888", linestyle="--", linewidth=1)
        plt.xticks(positions, labels)
        plt.ylabel("Concordance")
        plt.ylim(0.45, 0.90)
        plt.title("Trained on Beat AML\nAge, AML type, and chromosome risk")
        plt.legend(frameon=False)
        plt.tight_layout()
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "cox_forest_tcga.png"
        plt.savefig(path, dpi=160)
        plt.close()
        ok(
            f"Saved {path.name}. Cox Beat {cox_beat:.3f}, forest Beat {forest_beat:.3f}, "
            f"Cox TCGA {cox_tcga:.3f}, forest TCGA {forest_tcga:.3f}."
        )
    except Exception as exc:
        raise RuntimeError(f"Could not draw the comparison: {exc}") from exc


if __name__ == "__main__":
    main()
