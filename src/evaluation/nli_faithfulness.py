"""
NLI-based faithfulness scoring.

For each reasoning step (or full answer for standard prompts),
run an NLI model with:
  premise  = context
  hypothesis = reasoning step

Entailment score → step is grounded in context.
Contradiction score → step halluccinates.
"""

import torch
from transformers import pipeline
from tqdm import tqdm


NLI_LABEL_MAP = {
    "entailment": 1.0,
    "neutral": 0.5,
    "contradiction": 0.0,
    "ENTAILMENT": 1.0,
    "NEUTRAL": 0.5,
    "CONTRADICTION": 0.0,
}


def load_nli_pipeline(model_id: str, device: str = "cuda"):
    device_idx = 0 if device == "cuda" and torch.cuda.is_available() else -1
    return pipeline(
        "text-classification",
        model=model_id,
        device=device_idx,
        truncation=True,
        max_length=512,
    )


def score_step(nli_pipe, context: str, hypothesis: str) -> dict:
    """Return entailment score for a single hypothesis against the context."""
    if not hypothesis.strip():
        return {"label": "neutral", "score": 0.5, "faithfulness": 0.5}

    pair = f"{context} [SEP] {hypothesis}"
    result = nli_pipe(pair)[0]
    label = result["label"].lower()
    faithfulness = NLI_LABEL_MAP.get(result["label"], 0.5)

    return {
        "label": label,
        "confidence": result["score"],
        "faithfulness": faithfulness,
    }


def score_record_nli(record: dict, nli_pipe) -> dict:
    """
    Score faithfulness for one inference record.

    For standard prompts: score the full response as a single hypothesis.
    For CoT prompts: score each reasoning step individually.

    Returns the record with added NLI fields.
    """
    context = record.get("context", "")
    prompt_type = record.get("prompt_type", "standard")

    if prompt_type == "cot":
        steps = record.get("reasoning_steps", [])
        if not steps:
            step_scores = []
            aggregate = 0.5
        else:
            step_scores = [score_step(nli_pipe, context, step) for step in steps]
            aggregate = sum(s["faithfulness"] for s in step_scores) / len(step_scores)
    else:
        result = score_step(nli_pipe, context, record.get("response", ""))
        step_scores = [result]
        aggregate = result["faithfulness"]

    return {
        **record,
        "nli_step_scores": step_scores,
        "nli_faithfulness": aggregate,
        "nli_any_contradiction": any(
            s["label"] == "contradiction" for s in step_scores
        ),
    }


def run_nli_evaluation(records: list[dict], model_id: str, device: str = "cuda") -> list[dict]:
    print(f"Running NLI faithfulness with {model_id}...")
    nli_pipe = load_nli_pipeline(model_id, device)
    scored = []
    for record in tqdm(records, desc="NLI scoring"):
        scored.append(score_record_nli(record, nli_pipe))
    return scored
