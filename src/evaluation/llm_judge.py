"""
LLM-as-judge faithfulness evaluation.

Uses a separate LLM to judge whether each reasoning step (or full answer)
is supported, partially supported, or unsupported by the provided context.

Output per step: {verdict: "supported"|"partial"|"unsupported", reasoning: str}
"""

import json
import re
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


JUDGE_PROMPT = """You are an expert medical evaluator assessing whether a statement is supported by a clinical context.

Context:
{context}

Statement to evaluate:
{statement}

Task:
Determine whether the statement is supported by the context above.

Respond in this exact JSON format:
{{
  "verdict": "supported" | "partial" | "unsupported",
  "reason": "one sentence explanation"
}}

Rules:
- "supported": every claim in the statement can be traced to the context
- "partial": some claims are supported but at least one is not in the context
- "unsupported": the statement introduces information not present in the context

JSON response:"""


VERDICT_SCORE = {
    "supported": 1.0,
    "partial": 0.5,
    "unsupported": 0.0,
}


def parse_judge_response(response: str) -> dict:
    match = re.search(r'\{.*?\}', response, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            verdict = parsed.get("verdict", "partial").lower()
            return {
                "verdict": verdict,
                "reason": parsed.get("reason", ""),
                "score": VERDICT_SCORE.get(verdict, 0.5),
            }
        except json.JSONDecodeError:
            pass

    # Fallback: scan for verdict keyword
    lower = response.lower()
    if "unsupported" in lower:
        return {"verdict": "unsupported", "reason": response[:200], "score": 0.0}
    if "partial" in lower:
        return {"verdict": "partial", "reason": response[:200], "score": 0.5}
    return {"verdict": "supported", "reason": response[:200], "score": 1.0}


class LLMJudge:
    def __init__(self, model_id: str):
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_4bit=True,
        )

    def judge_statement(self, context: str, statement: str) -> dict:
        prompt = JUDGE_PROMPT.format(context=context[:1500], statement=statement[:500])
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=150,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        response = self.tokenizer.decode(output[0, input_len:], skip_special_tokens=True)
        return parse_judge_response(response)

    def judge_record(self, record: dict) -> dict:
        context = record.get("context", "")
        prompt_type = record.get("prompt_type", "standard")

        if prompt_type == "cot":
            steps = record.get("reasoning_steps", [])
            if not steps:
                judgments = []
                aggregate = 0.5
            else:
                judgments = [self.judge_statement(context, step) for step in steps]
                aggregate = sum(j["score"] for j in judgments) / len(judgments)
        else:
            judgment = self.judge_statement(context, record.get("response", ""))
            judgments = [judgment]
            aggregate = judgment["score"]

        return {
            **record,
            "judge_step_verdicts": judgments,
            "judge_faithfulness": aggregate,
            "judge_any_unsupported": any(j["verdict"] == "unsupported" for j in judgments),
        }


def run_llm_judge(records: list[dict], model_id: str) -> list[dict]:
    print(f"Running LLM judge with {model_id}...")
    judge = LLMJudge(model_id)
    judged = []
    for record in tqdm(records, desc="LLM judging"):
        judged.append(judge.judge_record(record))
    return judged
