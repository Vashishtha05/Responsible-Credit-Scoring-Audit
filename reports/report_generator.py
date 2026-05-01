"""
Report generator — uses Qwen2.5:7b via Ollama to write
a natural language responsible AI audit report from findings.
"""
from __future__ import annotations
import json
import requests
import os
from loguru import logger

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen2.5:7b"


def _call_ollama(prompt: str, system: str = "") -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {"temperature": 0.3, "num_predict": 1024},
    }
    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        logger.error(f"Ollama call failed: {e}")
        return f"[Report generation failed: {e}]"


def generate_audit_report(
    fairness_df,
    proxy_findings: dict,
    model_results: list,
    output_path: str = "reports/audit_report.md",
) -> str:
    """Generate full responsible AI audit report using Qwen2.5."""

    # Prepare structured findings summary for the LLM
    findings_summary = json.dumps({
        "fairness_violations": fairness_df[fairness_df["di_violation"] | fairness_df["dp_violation"]].to_dict(orient="records"),
        "proxy_findings": {k: v["finding"] for k, v in proxy_findings.items()},
        "model_aucs": {r.name: r.test_auc for r in model_results},
        "model_brier_scores": {r.name: r.brier_score for r in model_results},
    }, indent=2)

    system_prompt = """You are a responsible AI auditor specializing in financial services and regulated industries.
You write rigorous, concise audit reports that highlight fairness concerns, explain their regulatory implications,
and recommend concrete mitigations. Your audience is a technical AI team at a financial institution."""

    prompt = f"""Write a structured responsible AI audit report for a credit scoring system based on these findings:

{findings_summary}

The report must include:
1. Executive Summary (3-4 sentences)
2. Performance vs Fairness Trade-off Analysis — which model performs best vs which is fairest, and the tension between them
3. Fairness Violation Analysis — for each violation, explain what it means in practice (e.g., who gets wrongly denied credit)
4. Proxy Variable Risk — explain the regulatory risk of using personal_status as a proxy for sex
5. Deployment Recommendation — which model should be deployed in a regulated environment and why (it may NOT be the highest AUC model)
6. Mitigations — 3 concrete technical steps to reduce bias before deployment

Be specific, cite the numbers, and make the responsible AI implications clear."""

    logger.info("Generating audit report with Qwen2.5:7b...")
    report = _call_ollama(prompt, system_prompt)

    # Save report
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write("# Responsible AI Audit Report — Credit Scoring System\n\n")
        f.write(report)

    logger.success(f"Audit report saved: {output_path}")
    return report


def explain_individual_prediction(
    sample: dict,
    shap_values: list[tuple[str, float]],
    prediction: int,
    model_name: str,
) -> str:
    """Generate plain-English explanation for a single prediction using Qwen2.5."""
    top_features = sorted(shap_values, key=lambda x: abs(x[1]), reverse=True)[:5]
    features_str = "\n".join(
        f"- {name}: SHAP={val:+.4f} ({'increases' if val > 0 else 'decreases'} credit approval probability)"
        for name, val in top_features
    )

    prompt = f"""A credit scoring model ({model_name}) made this prediction:
Decision: {'APPROVED' if prediction == 1 else 'DENIED'}

Top factors that drove this decision:
{features_str}

Write a clear, plain-English explanation (3-4 sentences) of why this decision was made.
This explanation will be shown to a compliance officer reviewing the decision.
Highlight any factors that may raise fairness concerns."""

    return _call_ollama(prompt)
