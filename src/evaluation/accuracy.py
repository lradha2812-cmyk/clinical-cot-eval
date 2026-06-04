"""
Answer-level accuracy metrics: exact match, F1, per-dataset breakdown.
"""

import re
from collections import Counter


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def token_f1(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize(prediction).split()
    gold_tokens = normalize(ground_truth).split()

    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_common = sum(common.values())

    if num_common == 0:
        return 0.0

    precision = num_common / len(pred_tokens)
    recall = num_common / len(gold_tokens)
    return (2 * precision * recall) / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> bool:
    return normalize(prediction) == normalize(ground_truth)


def compute_accuracy_metrics(records: list[dict]) -> dict:
    """Compute per-record and aggregate accuracy metrics."""
    results = []
    for r in records:
        pred = str(r.get("predicted_answer", ""))
        gold = str(r.get("answer", ""))
        em = exact_match(pred, gold)
        f1 = token_f1(pred, gold)
        results.append({
            **r,
            "exact_match": em,
            "token_f1": f1,
        })

    total = len(results)
    em_score = sum(r["exact_match"] for r in results) / total if total else 0
    f1_score = sum(r["token_f1"] for r in results) / total if total else 0

    # Per-dataset breakdown
    datasets = set(r["dataset"] for r in results)
    per_dataset = {}
    for ds in datasets:
        ds_records = [r for r in results if r["dataset"] == ds]
        per_dataset[ds] = {
            "exact_match": sum(r["exact_match"] for r in ds_records) / len(ds_records),
            "token_f1": sum(r["token_f1"] for r in ds_records) / len(ds_records),
            "count": len(ds_records),
        }

    return {
        "records": results,
        "aggregate": {"exact_match": em_score, "token_f1": f1_score, "count": total},
        "per_dataset": per_dataset,
    }
