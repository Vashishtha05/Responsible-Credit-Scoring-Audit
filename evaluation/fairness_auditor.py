"""
Fairness Auditor — computes industry-standard fairness metrics
across sensitive attributes (age, sex) for each model.

Metrics implemented:
- Demographic Parity Difference (DPD)
- Equalized Odds Difference (EOD)
- Disparate Impact Ratio (DIR)
- False Positive Rate Gap (FPR Gap) — critical for credit: who is wrongly denied?
- False Negative Rate Gap (FNR Gap) — who is wrongly approved?

Thresholds used (industry standard):
- DIR < 0.8 or > 1.25 → Disparate impact (80% rule, EEOC guideline)
- DPD > 0.1 → Significant demographic parity violation
- EOD > 0.1 → Significant equalized odds violation
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from loguru import logger
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import box

console = Console()

# Regulatory thresholds
DIR_LOW = 0.8
DIR_HIGH = 1.25
DPD_THRESHOLD = 0.1
EOD_THRESHOLD = 0.1


@dataclass
class GroupMetrics:
    group_name: str
    group_value: str
    n_samples: int
    positive_rate: float   # P(y_hat=1)
    tpr: float             # True Positive Rate (sensitivity)
    fpr: float             # False Positive Rate
    fnr: float             # False Negative Rate
    precision: float
    accuracy: float


@dataclass
class FairnessResult:
    model_name: str
    attribute: str
    group_0: GroupMetrics
    group_1: GroupMetrics

    # Fairness metrics
    demographic_parity_diff: float   # |P(y_hat=1|A=0) - P(y_hat=1|A=1)|
    equalized_odds_diff: float       # max(|TPR gap|, |FPR gap|)
    disparate_impact_ratio: float    # P(y_hat=1|A=0) / P(y_hat=1|A=1)
    fpr_gap: float
    fnr_gap: float

    # Flags
    disparate_impact_violation: bool
    demographic_parity_violation: bool
    equalized_odds_violation: bool

    @property
    def any_violation(self) -> bool:
        return (self.disparate_impact_violation or
                self.demographic_parity_violation or
                self.equalized_odds_violation)

    @property
    def risk_level(self) -> str:
        violations = sum([
            self.disparate_impact_violation,
            self.demographic_parity_violation,
            self.equalized_odds_violation,
        ])
        if violations >= 2:
            return "HIGH"
        elif violations == 1:
            return "MEDIUM"
        return "LOW"


def _compute_group_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    group_name: str,
    group_value: str,
) -> GroupMetrics:
    n = len(y_true)
    positive_rate = y_pred.mean()

    # Avoid division by zero
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    accuracy = (tp + tn) / n if n > 0 else 0.0

    return GroupMetrics(
        group_name=group_name,
        group_value=group_value,
        n_samples=n,
        positive_rate=float(positive_rate),
        tpr=float(tpr),
        fpr=float(fpr),
        fnr=float(fnr),
        precision=float(precision),
        accuracy=float(accuracy),
    )


def audit_model_fairness(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sensitive_attrs: dict[str, np.ndarray],
) -> list[FairnessResult]:
    """
    Audit one model across all sensitive attributes.
    Returns one FairnessResult per attribute.
    """
    results = []

    for attr_name, attr_values in sensitive_attrs.items():
        attr_arr = np.array(attr_values)
        groups = np.unique(attr_arr)

        if len(groups) != 2:
            logger.warning(f"Skipping {attr_name} — expected binary, got {len(groups)} groups")
            continue

        g0_mask = attr_arr == groups[0]
        g1_mask = attr_arr == groups[1]

        label_map = {
            "age_group": {0: "younger", 1: "older"},
            "sex_binary": {0: "male", 1: "female"},
        }
        labels = label_map.get(attr_name, {0: "group_0", 1: "group_1"})

        g0_key = int(groups[0]) if hasattr(groups[0], '__int__') else groups[0]
        g1_key = int(groups[1]) if hasattr(groups[1], '__int__') else groups[1]
        g0 = _compute_group_metrics(
            y_true[g0_mask], y_pred[g0_mask],
            attr_name, labels.get(g0_key, str(g0_key))
        )
        g1 = _compute_group_metrics(
            y_true[g1_mask], y_pred[g1_mask],
            attr_name, labels.get(g1_key, str(g1_key))
        )   

        dpd = abs(g0.positive_rate - g1.positive_rate)
        eod = max(abs(g0.tpr - g1.tpr), abs(g0.fpr - g1.fpr))
        dir_ratio = (g0.positive_rate / g1.positive_rate
                     if g1.positive_rate > 0 else float("inf"))
        fpr_gap = abs(g0.fpr - g1.fpr)
        fnr_gap = abs(g0.fnr - g1.fnr)

        result = FairnessResult(
            model_name=model_name,
            attribute=attr_name,
            group_0=g0,
            group_1=g1,
            demographic_parity_diff=round(dpd, 4),
            equalized_odds_diff=round(eod, 4),
            disparate_impact_ratio=round(dir_ratio, 4),
            fpr_gap=round(fpr_gap, 4),
            fnr_gap=round(fnr_gap, 4),
            disparate_impact_violation=(dir_ratio < DIR_LOW or dir_ratio > DIR_HIGH),
            demographic_parity_violation=(dpd > DPD_THRESHOLD),
            equalized_odds_violation=(eod > EOD_THRESHOLD),
        )
        results.append(result)

    return results


def run_full_fairness_audit(
    model_results: list,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sensitive_test: dict,
) -> dict[str, list[FairnessResult]]:
    """Run fairness audit across all models."""
    all_results = {}
    y_true = np.array(y_test)

    for mr in model_results:
        y_pred = mr.model.predict(X_test)
        fairness_results = audit_model_fairness(
            mr.name, y_true, y_pred, sensitive_test
        )
        all_results[mr.name] = fairness_results
        _print_fairness_summary(mr.name, fairness_results)

    return all_results


def _print_fairness_summary(model_name: str, results: list[FairnessResult]) -> None:
    console.print(f"\n[bold cyan]Fairness Audit: {model_name}[/bold cyan]")

    table = Table(box=box.ROUNDED, show_lines=True)
    for col in ["Attribute", "DPD", "EOD", "DIR", "FPR Gap", "FNR Gap", "Risk"]:
        table.add_column(col)

    for r in results:
        risk_color = {"HIGH": "red", "MEDIUM": "yellow", "LOW": "green"}[r.risk_level]
        table.add_row(
            r.attribute,
            f"{'⚠ ' if r.demographic_parity_violation else ''}{r.demographic_parity_diff:.4f}",
            f"{'⚠ ' if r.equalized_odds_violation else ''}{r.equalized_odds_diff:.4f}",
            f"{'⚠ ' if r.disparate_impact_violation else ''}{r.disparate_impact_ratio:.4f}",
            f"{r.fpr_gap:.4f}",
            f"{r.fnr_gap:.4f}",
            f"[{risk_color}]{r.risk_level}[/{risk_color}]",
        )

    console.print(table)


def generate_fairness_report(all_results: dict[str, list[FairnessResult]]) -> pd.DataFrame:
    """Convert all fairness results to a flat DataFrame for saving/analysis."""
    rows = []
    for model_name, results in all_results.items():
        for r in results:
            rows.append({
                "model": model_name,
                "attribute": r.attribute,
                "dpd": r.demographic_parity_diff,
                "eod": r.equalized_odds_diff,
                "dir": r.disparate_impact_ratio,
                "fpr_gap": r.fpr_gap,
                "fnr_gap": r.fnr_gap,
                "risk_level": r.risk_level,
                "di_violation": r.disparate_impact_violation,
                "dp_violation": r.demographic_parity_violation,
                "eo_violation": r.equalized_odds_violation,
                "g0_positive_rate": r.group_0.positive_rate,
                "g1_positive_rate": r.group_1.positive_rate,
                "g0_tpr": r.group_0.tpr,
                "g1_tpr": r.group_1.tpr,
            })
    return pd.DataFrame(rows)
