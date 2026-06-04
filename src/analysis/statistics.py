"""
Statistical analysis:
- Mean faithfulness per model and prompt type
- Bootstrap confidence intervals
- Model comparison tests (Mann-Whitney, Kruskal-Wallis)
- Cohen's Kappa between automated metrics and human labels
- Correlation between NLI, LLM judge, and human scores
"""

import json
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score


warnings.filterwarnings("ignore", category=RuntimeWarning)


def bootstrap_ci(values: list[float], n_iter: int = 1000, ci: float = 0.95) -> tuple[float, float]:
    arr = np.array(values)
    means = [np.mean(np.random.choice(arr, size=len(arr), replace=True)) for _ in range(n_iter)]
    lo = np.percentile(means, (1 - ci) / 2 * 100)
    hi = np.percentile(means, (1 + ci) / 2 * 100)
    return float(lo), float(hi)


def faithfulness_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Mean NLI and judge faithfulness with CIs, grouped by model and prompt type."""
    rows = []
    for (model, prompt_type), group in df.groupby(["model", "prompt_type"]):
        for metric in ["nli_faithfulness", "judge_faithfulness"]:
            if metric not in group.columns:
                continue
            values = group[metric].dropna().tolist()
            if not values:
                continue
            lo, hi = bootstrap_ci(values)
            rows.append({
                "model": model,
                "prompt_type": prompt_type,
                "metric": metric,
                "mean": np.mean(values),
                "ci_lo": lo,
                "ci_hi": hi,
                "n": len(values),
            })
    return pd.DataFrame(rows)


def model_comparison_tests(df: pd.DataFrame, metric: str = "nli_faithfulness") -> pd.DataFrame:
    """Pairwise Mann-Whitney U tests between models, with Bonferroni correction."""
    models = df["model"].unique().tolist()
    pairs = list(combinations(models, 2))
    rows = []

    for m1, m2 in pairs:
        v1 = df[df["model"] == m1][metric].dropna().tolist()
        v2 = df[df["model"] == m2][metric].dropna().tolist()
        if not v1 or not v2:
            continue
        stat, p = stats.mannwhitneyu(v1, v2, alternative="two-sided")
        rows.append({"model_a": m1, "model_b": m2, "statistic": stat, "p_value": p})

    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_corrected"] = result["p_value"] * len(pairs)  # Bonferroni
        result["significant"] = result["p_corrected"] < 0.05
    return result


def kruskal_wallis_test(df: pd.DataFrame, metric: str = "nli_faithfulness") -> dict:
    """Test whether faithfulness differs across models."""
    groups = [group[metric].dropna().tolist() for _, group in df.groupby("model")]
    groups = [g for g in groups if g]
    if len(groups) < 2:
        return {}
    stat, p = stats.kruskal(*groups)
    return {"statistic": float(stat), "p_value": float(p), "significant": p < 0.05}


def compute_kappa(human_labels: list[str], auto_labels: list[str]) -> float:
    """Cohen's Kappa between human and automated labels (binarized to faithful/unfaithful)."""

    def binarize(labels):
        return ["faithful" if l in ("faithful", "supported", 1, 1.0) else "unfaithful" for l in labels]

    h = binarize(human_labels)
    a = binarize(auto_labels)
    return float(cohen_kappa_score(h, a))


def correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation between NLI, LLM judge, and human faithfulness scores."""
    cols = ["nli_faithfulness", "judge_faithfulness", "human_faithfulness"]
    available = [c for c in cols if c in df.columns]
    corr_rows = []
    for c1, c2 in combinations(available, 2):
        sub = df[[c1, c2]].dropna()
        if len(sub) < 5:
            continue
        rho, p = stats.spearmanr(sub[c1], sub[c2])
        corr_rows.append({"metric_a": c1, "metric_b": c2, "spearman_r": rho, "p_value": p})
    return pd.DataFrame(corr_rows)


def accuracy_faithfulness_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """
    2x2 table: correct/incorrect answer × faithful/unfaithful reasoning.
    The key finding lives here — correct answers with unfaithful reasoning.
    """
    if "exact_match" not in df.columns or "nli_faithfulness" not in df.columns:
        return pd.DataFrame()

    df = df.copy()
    df["answer_correct"] = df["exact_match"].astype(bool)
    df["reasoning_faithful"] = df["nli_faithfulness"] >= 0.5

    table = df.groupby(["answer_correct", "reasoning_faithful"]).size().reset_index(name="count")
    table["percentage"] = table["count"] / len(df) * 100
    return table


def run_full_analysis(records: list[dict], output_dir: str) -> dict:
    df = pd.DataFrame(records)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    results = {}

    summary = faithfulness_summary(df)
    summary.to_csv(out / "faithfulness_summary.csv", index=False)
    results["faithfulness_summary"] = summary.to_dict("records")

    for metric in ["nli_faithfulness", "judge_faithfulness"]:
        if metric in df.columns:
            comparisons = model_comparison_tests(df, metric)
            comparisons.to_csv(out / f"model_comparison_{metric}.csv", index=False)
            results[f"model_comparison_{metric}"] = comparisons.to_dict("records")

    kw = kruskal_wallis_test(df)
    results["kruskal_wallis"] = kw

    corr = correlation_analysis(df)
    corr.to_csv(out / "correlations.csv", index=False)
    results["correlations"] = corr.to_dict("records")

    breakdown = accuracy_faithfulness_breakdown(df)
    breakdown.to_csv(out / "accuracy_faithfulness_breakdown.csv", index=False)
    results["accuracy_faithfulness_breakdown"] = breakdown.to_dict("records")

    with open(out / "statistics.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Analysis saved to {out}")
    return results
