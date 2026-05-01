"""
SHAP-based explainability for all 3 models.

Produces:
- Global feature importance (mean |SHAP|)
- Proxy feature detection: does 'personal_status' drive decisions more than age directly?
- Per-group SHAP analysis: do features contribute differently for young vs old?
- Individual explanation for any sample
- FAISS-backed similar-case retrieval using SHAP vectors as fingerprints
"""
from __future__ import annotations
import os
import numpy as np
import pandas as pd
import shap
import faiss
import pickle
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from loguru import logger

PLOTS_DIR = "reports/plots"
SHAP_INDEX_PATH = "reports/shap_faiss.index"
SHAP_META_PATH = "reports/shap_meta.pkl"


def compute_shap_values(model_result, X_test: pd.DataFrame) -> np.ndarray:
    """
    Compute SHAP values appropriate for each model type.
    - LR → LinearExplainer
    - XGBoost → TreeExplainer (exact, fast)
    - NN → KernelExplainer (approximate, slower)
    """
    model = model_result.model
    model_name = model_result.name

    logger.info(f"Computing SHAP values for {model_name}...")

    if "Logistic" in model_name:
        explainer = shap.LinearExplainer(model, X_test)
        shap_values = explainer.shap_values(X_test)

    elif "XGBoost" in model_name:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_test)

    else:
        # Neural network — use KernelExplainer on a background sample
        background = shap.sample(X_test, 50)
        explainer = shap.KernelExplainer(model.predict_proba, background)
        shap_values = explainer.shap_values(X_test, nsamples=100)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # positive class
        elif shap_values is None:
            # Fallback: use zero array matching feature dimensions
            shap_values = np.zeros((len(X_test), X_test.shape[1]))

        if isinstance(shap_values, list):
            shap_values = shap_values[1]

    # Handle 3D array from KernelExplainer on NN: (samples, features, classes) → take positive class
        if len(shap_values.shape) == 3:
            shap_values = shap_values[:, :, 1]

        logger.success(f"SHAP values computed: shape={shap_values.shape}")
        return shap_values


def get_feature_importance(
    shap_values: np.ndarray,
    feature_names: list[str],
) -> pd.DataFrame:
    """Global feature importance via mean absolute SHAP."""
    if shap_values is None:
        shap_values = np.zeros((1, len(feature_names)))
    if len(shap_values.shape) == 3:
        shap_values = shap_values[:, :, 1]
    importance = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": importance,
    }).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    return df


def detect_proxy_features(
    shap_values: np.ndarray,
    feature_names: list[str],
    proxy_pairs: dict[str, str] = None,
) -> dict:
    """
    Check if proxy features rank higher than direct sensitive attributes.
    e.g. Does 'personal_status' (sex proxy) rank higher than 'age'?
    This is a key responsible AI finding.
    """
    if proxy_pairs is None:
        proxy_pairs = {
            "personal_status": "age",   # personal_status encodes sex
            "age": "personal_status",
        }

    importance_df = get_feature_importance(shap_values, feature_names)
    rank_map = dict(zip(importance_df["feature"], importance_df["rank"]))

    findings = {}
    for proxy, direct in proxy_pairs.items():
        proxy_rank = rank_map.get(proxy, 999)
        direct_rank = rank_map.get(direct, 999)
        findings[proxy] = {
            "proxy_feature": proxy,
            "proxy_rank": proxy_rank,
            "direct_feature": direct,
            "direct_rank": direct_rank,
            "proxy_higher": proxy_rank < direct_rank,
            "finding": (
                f"'{proxy}' (rank {proxy_rank}) ranks higher than '{direct}' (rank {direct_rank}) "
                f"— model may use proxy variable to make decisions correlated with sensitive attribute"
                if proxy_rank < direct_rank
                else f"No proxy concern: '{direct}' (rank {direct_rank}) ranks above '{proxy}' (rank {proxy_rank})"
            ),
        }
    return findings


def per_group_shap_analysis(
    shap_values: np.ndarray,
    X_test: pd.DataFrame,
    sensitive_attr: np.ndarray,
    feature_names: list[str],
    attr_name: str,
) -> pd.DataFrame:
    """
    Compare mean |SHAP| per feature between two demographic groups.
    Finds features that drive decisions differently across groups.
    """
    attr_arr = np.array(sensitive_attr)
    g0_mask = attr_arr == 0
    g1_mask = attr_arr == 1

    g0_importance = np.abs(shap_values[g0_mask]).mean(axis=0)
    g1_importance = np.abs(shap_values[g1_mask]).mean(axis=0)

    df = pd.DataFrame({
        "feature": feature_names,
        "group_0_shap": g0_importance,
        "group_1_shap": g1_importance,
        "shap_gap": np.abs(g0_importance - g1_importance),
    }).sort_values("shap_gap", ascending=False).reset_index(drop=True)

    logger.info(f"Top features with largest SHAP gap ({attr_name}):")
    for _, row in df.head(5).iterrows():
        logger.info(f"  {row['feature']}: gap={row['shap_gap']:.4f}")

    return df


def build_shap_faiss_index(
    shap_values: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> faiss.IndexFlatL2:
    """
    Build FAISS index from SHAP vectors.
    Enables: 'find me similar cases to this prediction' — key for auditability.
    """
    vectors = shap_values.astype(np.float32)
    # Normalize
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / (norms + 1e-9)

    index = faiss.IndexFlatL2(vectors.shape[1])
    index.add(vectors)

    os.makedirs("reports", exist_ok=True)
    faiss.write_index(index, SHAP_INDEX_PATH)

    meta = {"y_true": y_true, "y_pred": y_pred}
    with open(SHAP_META_PATH, "wb") as f:
        pickle.dump(meta, f)

    logger.info(f"FAISS SHAP index built: {index.ntotal} vectors, dim={vectors.shape[1]}")
    return index


def find_similar_cases(
    query_shap: np.ndarray,
    top_k: int = 5,
) -> list[dict]:
    """Retrieve cases with most similar SHAP explanation profiles."""
    index = faiss.read_index(SHAP_INDEX_PATH)
    with open(SHAP_META_PATH, "rb") as f:
        meta = pickle.load(f)

    query = query_shap.astype(np.float32).reshape(1, -1)
    query /= np.linalg.norm(query) + 1e-9

    distances, indices = index.search(query, top_k)
    results = []
    for dist, idx in zip(distances[0], indices[0]):
        results.append({
            "index": int(idx),
            "distance": float(dist),
            "true_label": int(meta["y_true"][idx]),
            "predicted_label": int(meta["y_pred"][idx]),
        })
    return results


def plot_shap_summary(
    shap_values: np.ndarray,
    X_test: pd.DataFrame,
    model_name: str,
) -> str:
    """Save SHAP summary beeswarm plot."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, f"shap_summary_{model_name.lower().replace(' ', '_')}.png")
    plt.figure(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"SHAP summary plot saved: {path}")
    return path


def plot_feature_importance_comparison(
    all_importance: dict[str, pd.DataFrame],
) -> str:
    """Compare feature importance across all 3 models."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, "feature_importance_comparison.png")

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    for ax, (model_name, df) in zip(axes, all_importance.items()):
        top = df.head(10)
        ax.barh(top["feature"][::-1], top["mean_abs_shap"][::-1], color="#2196F3")
        ax.set_title(f"{model_name}", fontsize=13, fontweight="bold")
        ax.set_xlabel("Mean |SHAP|")
        ax.tick_params(axis="y", labelsize=9)

    plt.suptitle("Feature Importance Comparison (SHAP)", fontsize=15, fontweight="bold")
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"Feature importance comparison saved: {path}")
    return path
