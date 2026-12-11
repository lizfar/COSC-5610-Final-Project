"""Build the design matrix. Gene choice and scaling are fit on training patients only."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from config import EXTRA_GENE_COUNT, FAB_LEVELS, LITERATURE_GENES, RISK_LEVELS


def univariate_survival_scores(values, time, event):
    """Score-test statistic for each gene. Larger absolute value means a stronger survival link."""
    values = np.asarray(values, dtype=float)
    time = np.asarray(time, dtype=float)
    event = np.asarray(event).astype(bool)
    order = np.argsort(time, kind="mergesort")
    values = values[order]
    time = time[order]
    event = event[order]
    row_count, gene_count = values.shape
    suffix_sum = np.cumsum(values[::-1], axis=0)[::-1]
    suffix_square = np.cumsum((values * values)[::-1], axis=0)[::-1]
    time_change = np.empty(row_count, dtype=bool)
    time_change[0] = True
    time_change[1:] = time[1:] != time[:-1]
    group_start = np.maximum.accumulate(np.where(time_change, np.arange(row_count), 0))
    risk_sum = suffix_sum[group_start]
    risk_square = suffix_square[group_start]
    risk_count = (row_count - group_start).astype(float)[:, None]
    mean = risk_sum / risk_count
    variance = np.maximum(risk_square / risk_count - mean * mean, 0.0)
    centered = values - mean
    score = (centered * event[:, None]).sum(axis=0)
    information = (variance * event[:, None]).sum(axis=0)
    statistic = np.zeros(gene_count, dtype=float)
    usable = information > 1e-8
    statistic[usable] = score[usable] / np.sqrt(information[usable])
    return statistic


def choose_genes(gene_frame, time, event, allowed_genes):
    """Literature genes plus a few training-only genes with the strongest survival scores."""
    literature = [gene for gene in LITERATURE_GENES if gene in allowed_genes and gene in gene_frame.columns]
    candidates = [gene for gene in allowed_genes if gene in gene_frame.columns and gene not in literature]
    if not candidates or EXTRA_GENE_COUNT <= 0:
        return literature
    scores = univariate_survival_scores(gene_frame[candidates].to_numpy(dtype=float), time, event)
    order = np.argsort(-np.abs(scores))
    extra = [candidates[index] for index in order[:EXTRA_GENE_COUNT]]
    return literature + extra


class DesignMatrix:
    """Age, AML type, chromosome risk, and selected genes, scaled from the training patients."""

    def __init__(self, use_clinical=True, genes=None):
        self.use_clinical = use_clinical
        self.genes = list(genes or [])
        self.scaler = StandardScaler()
        self.columns_ = []

    def _frame(self, patients, gene_frame):
        pieces = [patients[["age_years"]].astype(float).reset_index(drop=True)]
        if self.use_clinical:
            for level in FAB_LEVELS[1:] + ["UNKNOWN"]:
                pieces.append(pd.Series((patients["fab"].to_numpy() == level).astype(float), name=f"fab_{level}"))
            for level in RISK_LEVELS[1:]:
                pieces.append(
                    pd.Series(
                        (patients["cytogenetic_risk"].to_numpy() == level).astype(float),
                        name=f"risk_{level}",
                    )
                )
        if self.genes:
            pieces.append(gene_frame[self.genes].astype(float).reset_index(drop=True))
        frame = pd.concat(pieces, axis=1)
        frame.columns = [str(column) for column in frame.columns]
        return frame

    def fit(self, patients, gene_frame):
        frame = self._frame(patients, gene_frame)
        self.columns_ = list(frame.columns)
        self.scaler.fit(frame.to_numpy(dtype=float))
        return self

    def transform(self, patients, gene_frame):
        frame = self._frame(patients, gene_frame)
        frame = frame.reindex(columns=self.columns_, fill_value=0.0)
        return self.scaler.transform(frame.to_numpy(dtype=float))

    def fit_transform(self, patients, gene_frame):
        self.fit(patients, gene_frame)
        return self.transform(patients, gene_frame)
