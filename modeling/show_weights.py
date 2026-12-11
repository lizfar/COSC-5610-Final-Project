"""Print the Cox weights used for the Beat AML risk score."""

import numpy as np
import pandas as pd

from config import RESULTS_DIR, RIDGE_ALPHA
from modeling.data import analysis_mask, load_cohort
from modeling.evaluate import _design_for_model, _fit_survival_model, _new_model
from modeling.features import choose_genes
from preprocessing.logutil import ok, step


def main():
    try:
        step("Refitting the Beat AML Cox model to read its weights.")
        patients, genes = load_cohort("beat")
        other_patients, other_genes = load_cohort("tcga")
        keep = analysis_mask(patients)
        patients = patients.loc[keep].copy()
        genes = genes.loc[patients.index].copy()
        allowed = sorted(set(genes.columns) & set(other_genes.columns))
        chosen = choose_genes(genes, patients["os_days"].to_numpy(), patients["event"].to_numpy(), allowed)
        design = _design_for_model("cox_full", chosen)
        features = design.fit_transform(patients, genes)
        model = _new_model("cox_full", 42)
        _fit_survival_model(model, features, patients)
        rows = []
        for name, coefficient, center, spread in zip(
            design.columns_, model.coef_, design.scaler.mean_, design.scaler.scale_
        ):
            original_weight = float(coefficient / spread) if spread else np.nan
            rows.append(
                {
                    "feature": name,
                    "scaled_weight": float(coefficient),
                    "original_weight": original_weight,
                    "hazard_ratio_for_one_original_unit": float(np.exp(original_weight)),
                }
            )
        frame = pd.DataFrame(rows).sort_values("scaled_weight", key=np.abs, ascending=False)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "beat_cox_weights.csv"
        frame.to_csv(path, index=False, encoding="utf-8")
        step(f"Genes in the score: {chosen}")
        step(f"Ridge penalty: {RIDGE_ALPHA}")
        ok(f"Saved {path.name}.")
        print(frame.to_string(index=False))
    except Exception as exc:
        raise RuntimeError(f"Could not read the Cox weights: {exc}") from exc


if __name__ == "__main__":
    main()
