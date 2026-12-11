"""Look for biased, shifted, or unusable data before any model is trusted."""

import numpy as np

from config import LITERATURE_GENES, RESULTS_DIR
from modeling.data import analysis_mask
from preprocessing.logutil import step, warn


def _km_median(time, event):
    order = np.argsort(time)
    time = np.asarray(time, dtype=float)[order]
    event = np.asarray(event).astype(bool)[order]
    survival = 1.0
    index = 0
    row_count = time.size
    while index < row_count:
        end = index + 1
        while end < row_count and time[end] == time[index]:
            end += 1
        at_risk = row_count - index
        deaths = int(event[index:end].sum())
        if at_risk > 0 and deaths:
            survival *= 1 - deaths / at_risk
        if survival <= 0.5:
            return float(time[index])
        index = end
    return np.nan


def audit_cohorts(cohorts):
    """Write a plain-language data check. cohorts maps a name to (patients, genes)."""
    try:
        step("Checking the cleaned tables for bias, missing labels, and study differences.")
        lines = ["Data checks before modeling", ""]
        warnings = []
        for name, (patients, genes) in cohorts.items():
            keep = analysis_mask(patients)
            used = patients.loc[keep]
            dropped_age = int((~patients["age_years"].notna()).sum())
            event_rate = float(used["event"].mean())
            follow = float(used["os_days"].median())
            known_2yr = used["os_2yr_death"].notna()
            excluded_2yr = used.loc[~known_2yr]
            included_2yr = used.loc[known_2yr]
            lines.append(f"{name}")
            lines.append(f"Patients in the modeling table: {len(patients)}. Used after requiring age: {int(keep.sum())}.")
            lines.append(f"Missing age removed: {dropped_age}.")
            lines.append(
                f"Deaths: {int(used['event'].sum())} of {len(used)} ({event_rate:.1%}). "
                f"Median recorded follow-up: {follow:.0f} days."
            )
            lines.append(
                "2-year label known: "
                f"{int(known_2yr.sum())}. Left blank because follow-up ended before 2 years: {int((~known_2yr).sum())}."
            )
            if len(excluded_2yr) and len(included_2yr):
                age_gap = float(excluded_2yr["age_years"].mean() - included_2yr["age_years"].mean())
                lines.append(
                    f"Mean age of people left out of the 2-year label: {excluded_2yr['age_years'].mean():.1f}. "
                    f"Mean age of people kept in it: {included_2yr['age_years'].mean():.1f}."
                )
                if abs(age_gap) > 5:
                    message = f"{name}: people without a 2-year label differ in age by {age_gap:.1f} years."
                    warnings.append(message)
                    warn(message)
            lines.append("Chromosome-risk counts: " + _counts(used["cytogenetic_risk"]))
            lines.append("AML-type counts: " + _counts(used["fab"]))
            for level in ["FAVORABLE", "INTERMEDIATE", "ADVERSE"]:
                group = used.loc[used["cytogenetic_risk"] == level]
                if len(group) >= 15:
                    median = _km_median(group["os_days"], group["event"])
                    if np.isfinite(median):
                        lines.append(f"Kaplan-Meier median survival for {level}: {median:.0f} days (n={len(group)}).")
                    else:
                        lines.append(
                            f"Kaplan-Meier median survival for {level}: more than half were still alive "
                            f"at the end of recorded follow-up (n={len(group)})."
                        )
            favorable = _km_median(
                used.loc[used["cytogenetic_risk"] == "FAVORABLE", "os_days"],
                used.loc[used["cytogenetic_risk"] == "FAVORABLE", "event"],
            )
            adverse = _km_median(
                used.loc[used["cytogenetic_risk"] == "ADVERSE", "os_days"],
                used.loc[used["cytogenetic_risk"] == "ADVERSE", "event"],
            )
            if np.isfinite(favorable) and np.isfinite(adverse) and favorable < adverse:
                message = (
                    f"{name}: favorable chromosome risk has shorter median survival than adverse risk. "
                    "That column does not behave as expected in this table."
                )
                warnings.append(message)
                warn(message)
            if "target_subset" in used.columns:
                for subset, subset_rows in used.groupby("target_subset"):
                    lines.append(
                        f"TARGET {subset}: {len(subset_rows)} patients, "
                        f"deaths {subset_rows['event'].mean():.1%}, "
                        f"median follow-up {subset_rows['os_days'].median():.0f} days."
                    )
                discovery = used.loc[used["target_subset"] == "DISCOVERY", "event"].mean()
                validation = used.loc[used["target_subset"] == "VALIDATION", "event"].mean()
                if np.isfinite(discovery) and np.isfinite(validation) and discovery - validation > 0.10:
                    message = (
                        "TARGET discovery patients die more often than validation patients. "
                        "The discovery list was enriched for relapse, so a model trained on all TARGET "
                        "patients is tilted toward harder cases."
                    )
                    warnings.append(message)
                    warn(message)
            finite_gap = float(used["os_days"].median())
            if finite_gap < 365:
                message = (
                    f"{name}: median follow-up is under one year, so the 2-year yes-or-no model "
                    "drops a large group whose 2-year outcome is still unknown."
                )
                warnings.append(message)
                warn(message)
            lines.append("")
        if "beat" in cohorts and "tcga" in cohorts:
            lines.extend(_gene_shift(cohorts["beat"][1], cohorts["tcga"][1]))
        lines.append("Warnings")
        if warnings:
            lines.extend(warnings)
        else:
            lines.append("No major data warning was triggered.")
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        path = RESULTS_DIR / "data_audit.txt"
        with open(path, "w", encoding="utf-8") as handle:
            handle.write("\n".join(lines) + "\n")
        step(f"Data check written to {path.name}.")
        return warnings
    except Exception as exc:
        raise RuntimeError(f"Data audit failed: {exc}") from exc


def _counts(series):
    counts = series.value_counts(dropna=False).to_dict()
    return ", ".join(f"{key} {value}" for key, value in counts.items())


def _gene_shift(beat_genes, tcga_genes):
    lines = ["Gene-level differences between Beat AML and TCGA"]
    shared = [gene for gene in LITERATURE_GENES if gene in beat_genes.columns and gene in tcga_genes.columns]
    large = []
    for gene in shared:
        beat = beat_genes[gene].to_numpy(dtype=float)
        tcga = tcga_genes[gene].to_numpy(dtype=float)
        pooled = np.sqrt(((beat.std() ** 2) + (tcga.std() ** 2)) / 2)
        effect = 0.0 if pooled == 0 else (beat.mean() - tcga.mean()) / pooled
        lines.append(f"{gene}: Beat mean {beat.mean():.2f}, TCGA mean {tcga.mean():.2f}, standardized difference {effect:.2f}.")
        if abs(effect) > 0.8:
            large.append(gene)
    if large:
        lines.append(
            "These literature genes differ strongly in scale between the adult studies: " + ", ".join(large) + ". "
            "The external test is reported both with Beat's scaling and with ranks computed inside each study."
        )
    else:
        lines.append("The literature genes do not show an extreme scale gap between Beat AML and TCGA.")
    lines.append("")
    return lines
