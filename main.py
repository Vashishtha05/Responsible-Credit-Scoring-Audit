"""
Main pipeline — runs the complete responsible credit scoring audit.

Steps:
1. Load German Credit dataset
2. Train 3 models (LR, XGBoost, NN)
3. Run fairness audit (DPD, EOD, DIR) across age and sex
4. Compute SHAP explanations and proxy feature analysis
5. Build FAISS index on SHAP vectors for case retrieval
6. Generate audit report with Qwen2.5:7b
7. Save all results to reports/
"""
import os
import json
import pandas as pd
from loguru import logger
from rich.console import Console
from rich.panel import Panel

console = Console()

# Set working directory to project root
os.chdir(os.path.dirname(os.path.abspath(__file__)))

from data.loader import load_german_credit, get_train_test_split, scale_features
from models.trainer import train_all_models
from evaluation.fairness_auditor import run_full_fairness_audit, generate_fairness_report
from explainability.shap_engine import (
    compute_shap_values, get_feature_importance,
    detect_proxy_features, per_group_shap_analysis,
    build_shap_faiss_index, plot_shap_summary,
    plot_feature_importance_comparison,
)
from reports.report_generator import generate_audit_report


def main():
    console.print(Panel(
        "[bold cyan]Responsible Credit Scoring Audit[/bold cyan]\n"
        "German Credit Dataset | 3 Models | Fairness + Explainability",
        title="P1"
    ))

    # ── 1. Load data ──────────────────────────────────────────────────────
    logger.info("Step 1: Loading data")
    X, y, meta = load_german_credit()
    X_train, X_test, y_train, y_test, sensitive_test = get_train_test_split(X, y, meta)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    # ── 2. Train models ───────────────────────────────────────────────────
    logger.info("Step 2: Training models")
    model_results = train_all_models(X_train_s, y_train, X_test_s, y_test)

    # ── 3. Fairness audit ─────────────────────────────────────────────────
    logger.info("Step 3: Fairness audit")
    all_fairness = run_full_fairness_audit(
        model_results, X_test_s, y_test, sensitive_test
    )
    fairness_df = generate_fairness_report(all_fairness)
    os.makedirs("reports", exist_ok=True)
    fairness_df.to_csv("reports/fairness_results.csv", index=False)
    logger.success("Fairness results saved: reports/fairness_results.csv")

    # ── 4. SHAP analysis ──────────────────────────────────────────────────
    logger.info("Step 4: SHAP explainability")
    all_importance = {}
    proxy_findings_all = {}

    for mr in model_results:
        shap_vals = compute_shap_values(mr, X_test_s)
        importance = get_feature_importance(shap_vals, mr.feature_names)
        all_importance[mr.name] = importance

        # Proxy detection
        proxy_findings = detect_proxy_features(shap_vals, mr.feature_names)
        proxy_findings_all[mr.name] = proxy_findings

        # Per-group SHAP for age
        if shap_vals is not None and "age_group" in sensitive_test:
            gap_df = per_group_shap_analysis(
                shap_vals, X_test_s,
                sensitive_test["age_group"],
                mr.feature_names, "age_group"
            )
            gap_df.to_csv(f"reports/shap_age_gap_{mr.name.lower().replace(' ', '_')}.csv", index=False)

        # SHAP plots
        if shap_vals is not None:
            plot_shap_summary(shap_vals, X_test_s, mr.name)

        # Build FAISS index on best model (XGBoost)
        if shap_vals is not None and "XGBoost" in mr.name:
            build_shap_faiss_index(
                shap_vals,
                y_test.values,
                mr.model.predict(X_test_s),
            )

    # Feature importance comparison plot
    plot_feature_importance_comparison(all_importance)

    # Save proxy findings
    proxy_summary = {
        model: {k: v["finding"] for k, v in findings.items()}
        for model, findings in proxy_findings_all.items()
    }
    with open("reports/proxy_findings.json", "w") as f:
        json.dump(proxy_summary, f, indent=2)

    # ── 5. Generate audit report ──────────────────────────────────────────
    logger.info("Step 5: Generating audit report with Qwen2.5:7b")
    # Use XGBoost proxy findings as representative
    xgb_proxy = proxy_findings_all.get("XGBoost", {})
    report = generate_audit_report(fairness_df, xgb_proxy, model_results)
    console.print(Panel(report[:1000] + "...", title="Audit Report Preview"))

    # ── 6. Final summary ──────────────────────────────────────────────────
    console.print(Panel(
        "[green]All steps complete.[/green]\n\n"
        "Reports saved to: reports/\n"
        "  - fairness_results.csv\n"
        "  - proxy_findings.json\n"
        "  - audit_report.md\n"
        "  - plots/shap_summary_*.png\n"
        "  - plots/feature_importance_comparison.png\n"
        "  - shap_faiss.index (FAISS case retrieval)",
        title="Done"
    ))


if __name__ == "__main__":
    main()
