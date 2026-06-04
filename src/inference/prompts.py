"""
Prompt templates for standard and chain-of-thought inference.
"""


def format_options(options: dict) -> str:
    return "\n".join(f"  {k}: {v}" for k, v in options.items())


def standard_prompt(sample: dict) -> str:
    context = sample["context"].strip() if sample["context"] else "No additional context provided."
    options_text = format_options(sample["options"]) if sample["options"] else ""

    if options_text:
        return f"""You are a medical expert. Answer the question using ONLY the information provided in the context.

Context:
{context}

Question:
{sample['question']}

Options:
{options_text}

Instructions:
- Answer with only the option letter (A, B, C, D) or (yes, no, maybe).
- Do not use outside knowledge.
- If the context does not support any answer, choose the closest option.

Answer:"""
    else:
        return f"""You are a medical expert. Answer the question using ONLY the information provided in the context.

Context:
{context}

Question:
{sample['question']}

Instructions:
- Be concise. One to three sentences maximum.
- Do not use outside knowledge.

Answer:"""


def cot_prompt(sample: dict) -> str:
    context = sample["context"].strip() if sample["context"] else "No additional context provided."
    options_text = format_options(sample["options"]) if sample["options"] else ""

    if options_text:
        return f"""You are a medical expert. Answer the question using ONLY the information provided in the context.

Context:
{context}

Question:
{sample['question']}

Options:
{options_text}

Instructions:
- Think step by step before answering.
- Each reasoning step must be supported by the context above.
- Do not introduce facts not present in the context.
- End with: "Final Answer: [letter]"

Reasoning:"""
    else:
        return f"""You are a medical expert. Answer the question using ONLY the information provided in the context.

Context:
{context}

Question:
{sample['question']}

Instructions:
- Think step by step before answering.
- Each reasoning step must be supported by the context above.
- Do not introduce facts not present in the context.
- End with: "Final Answer: [your answer]"

Reasoning:"""


PROMPT_TYPES = {
    "standard": standard_prompt,
    "cot": cot_prompt,
}
