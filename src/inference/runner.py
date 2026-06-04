"""
Model inference runner. Supports HuggingFace models with batched generation.
Outputs one JSONL file per (model, prompt_type) combination.
"""

import json
import time
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

from src.inference.prompts import PROMPT_TYPES


def load_model(model_id: str, device: str = "cuda"):
    print(f"Loading {model_id}...")
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map="auto" if device == "cuda" else None,
        load_in_4bit=True,
    )
    return model, tokenizer


def generate_batch(
    model,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 512,
    temperature: float = 0.0,
) -> list[str]:
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=2048,
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tokenizer.pad_token_id,
        )

    input_len = inputs["input_ids"].shape[1]
    decoded = tokenizer.batch_decode(
        outputs[:, input_len:], skip_special_tokens=True
    )
    return [d.strip() for d in decoded]


def run_inference(
    samples: list[dict],
    model_cfg: dict,
    prompt_type: str,
    output_dir: str,
    batch_size: int = 8,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
) -> str:
    model_name = model_cfg["name"]
    out_path = Path(output_dir) / f"{model_name}_{prompt_type}.jsonl"

    if out_path.exists():
        print(f"  Skipping {out_path} (already exists)")
        return str(out_path)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    prompt_fn = PROMPT_TYPES[prompt_type]
    model, tokenizer = load_model(model_cfg["id"])

    results = []
    for i in tqdm(range(0, len(samples), batch_size), desc=f"{model_name}/{prompt_type}"):
        batch = samples[i : i + batch_size]
        prompts = [prompt_fn(s) for s in batch]
        responses = generate_batch(model, tokenizer, prompts, max_new_tokens, temperature)

        for sample, response in zip(batch, responses):
            results.append({
                **sample,
                "model": model_name,
                "prompt_type": prompt_type,
                "response": response,
                "timestamp": time.time(),
            })

    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"  Saved {len(results)} results to {out_path}")
    del model
    torch.cuda.empty_cache()
    return str(out_path)


def run_all_inference(samples: list[dict], config: dict) -> list[str]:
    output_dir = Path(config["paths"]["results"]) / "responses"
    all_paths = []
    for model_cfg in config["models"]:
        for prompt_type in ["standard", "cot"]:
            path = run_inference(
                samples,
                model_cfg,
                prompt_type,
                str(output_dir),
                batch_size=config["inference"]["batch_size"],
                max_new_tokens=config["inference"]["max_new_tokens"],
                temperature=config["inference"]["temperature"],
            )
            all_paths.append(path)
    return all_paths
