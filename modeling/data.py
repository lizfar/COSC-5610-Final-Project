"""Load the cleaned patient tables and the matching gene matrices."""

import numpy as np
import pandas as pd

from config import FAB_LEVELS, LITERATURE_GENES, PROCESSED_DIR, RISK_LEVELS
from preprocessing.logutil import step


def load_cohort(name):
    """Return clinical rows and gene rows for one study, aligned on patient id."""
    try:
        step(f"Loading the cleaned {name} clinical table and gene matrix.")
        clinical_path = PROCESSED_DIR / f"{name}_patients.csv"
        gene_path = PROCESSED_DIR / f"{name}_logcpm.csv.gz"
        patients = pd.read_csv(clinical_path, encoding="utf-8")
        genes = pd.read_csv(gene_path, index_col=0, encoding="utf-8")
        patients["patient_id"] = patients["patient_id"].astype(str)
        genes.index = genes.index.astype(str)
        patients = patients.set_index("patient_id")
        shared = patients.index.intersection(genes.index)
        missing_genes = patients.index.difference(genes.index)
        if len(missing_genes):
            raise RuntimeError(f"{name} has {len(missing_genes)} clinical rows without gene rows.")
        if patients.index.duplicated().any() or genes.index.duplicated().any():
            raise RuntimeError(f"{name} has duplicate patient ids.")
        patients = patients.loc[shared].copy()
        genes = genes.loc[shared].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(genes.to_numpy(dtype=float)).all():
            bad = int((~np.isfinite(genes.to_numpy(dtype=float))).sum())
            raise RuntimeError(f"{name} gene matrix has {bad} non-finite values.")
        patients["fab"] = patients["fab"].where(patients["fab"].isin(FAB_LEVELS), "UNKNOWN")
        patients["cytogenetic_risk"] = patients["cytogenetic_risk"].where(
            patients["cytogenetic_risk"].isin(RISK_LEVELS), "UNKNOWN"
        )
        patients["event"] = patients["event"].astype(int)
        patients["os_days"] = pd.to_numeric(patients["os_days"], errors="coerce")
        patients["age_years"] = pd.to_numeric(patients["age_years"], errors="coerce")
        patients["os_2yr_death"] = pd.to_numeric(patients["os_2yr_death"], errors="coerce")
        step(f"{name}: {len(patients)} patients and {genes.shape[1]} genes are aligned.")
        return patients, genes
    except Exception as exc:
        raise RuntimeError(f"Could not load {name}: {exc}") from exc


def literature_genes_present(genes):
    return [gene for gene in LITERATURE_GENES if gene in genes.columns]


def analysis_mask(patients):
    """Patients with age and a positive survival time. Age is required by every model."""
    keep = patients["age_years"].notna() & patients["os_days"].gt(0) & patients["event"].isin([0, 1])
    return keep.to_numpy()
