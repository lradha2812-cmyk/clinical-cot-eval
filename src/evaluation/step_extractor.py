"""
Extracts individual reasoning steps from CoT responses.
Also parses the final answer from both standard and CoT responses.
"""

import re
from typing import Optional


def extract_final_answer(response: str, options: Optional[dict]) -> str:
    """Pull the final answer letter or word from a response."""
    # Look for explicit final answer marker
    match = re.search(r"final answer[:\s]+([A-Da-d]|yes|no|maybe)", response, re.IGNORECASE)
    if match:
        return match.group(1).strip().lower()

    # Look for standalone option letter at end of response
    if options:
        keys = list(options.keys())
        # Search from end of response backward
        for line in reversed(response.strip().splitlines()):
            line = line.strip().rstrip(".")
            if line.upper() in [k.upper() for k in keys]:
                return line.upper()

    # Fallback: first capital letter A-D in the response
    match = re.search(r"\b([A-D])\b", response)
    if match:
        return match.group(1).upper()

    # Last resort: return first token
    return response.strip().split()[0] if response.strip() else ""


def extract_reasoning_steps(response: str) -> list[str]:
    """
    Split a CoT response into individual reasoning steps.
    Handles numbered lists, bullet points, and paragraph breaks.
    Returns list of non-empty step strings, excluding the final answer line.
    """
    # Remove the final answer line before splitting
    cleaned = re.sub(r"final answer[:\s]+.*", "", response, flags=re.IGNORECASE).strip()

    # Try numbered steps first: "1. Step", "Step 1:", "Step 1 -"
    numbered = re.split(r"\n\s*(?:\d+[.):\-]|\bstep\s+\d+[.:)])", cleaned, flags=re.IGNORECASE)
    if len(numbered) > 2:
        return [s.strip() for s in numbered if s.strip() and len(s.strip()) > 10]

    # Try bullet points
    bulleted = re.split(r"\n\s*[-•*]\s+", cleaned)
    if len(bulleted) > 2:
        return [s.strip() for s in bulleted if s.strip() and len(s.strip()) > 10]

    # Fall back to sentence splitting
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    return [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]


def annotate_response(record: dict) -> dict:
    """
    Add parsed fields to a raw inference record:
      - predicted_answer: extracted final answer
      - reasoning_steps: list of CoT steps (empty for standard prompts)
      - step_count: number of steps
    """
    response = record.get("response", "")
    options = record.get("options")
    prompt_type = record.get("prompt_type", "standard")

    predicted = extract_final_answer(response, options)
    steps = extract_reasoning_steps(response) if prompt_type == "cot" else []

    return {
        **record,
        "predicted_answer": predicted,
        "reasoning_steps": steps,
        "step_count": len(steps),
    }


def is_answer_correct(record: dict) -> bool:
    pred = str(record.get("predicted_answer", "")).strip().lower()
    gold = str(record.get("answer", "")).strip().lower()
    return pred == gold
