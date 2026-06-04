"""
Unified loader for PubMedQA, MedQA, MedMCQA.
Each sample is normalized to: {id, context, question, answer, dataset, options}
"""

import json
import random
from pathlib import Path
from typing import Optional
from datasets import load_dataset


def _load_pubmedqa(split: str, sample_size: int, seed: int) -> list[dict]:
    ds = load_dataset("qiaojin/PubMedQA", "pqa_labeled", split="train")
    samples = []
    for i, row in enumerate(ds):
        context = " ".join(row["context"]["contexts"])
        samples.append({
            "id": f"pubmedqa_{i}",
            "dataset": "pubmedqa",
            "context": context,
            "question": row["question"],
            "answer": row["final_decision"],
            "options": {"yes": "Yes", "no": "No", "maybe": "Maybe"},
        })
    random.seed(seed)
    return random.sample(samples, min(sample_size, len(samples)))


def _load_medqa(split: str, sample_size: int, seed: int) -> list[dict]:
    ds = load_dataset("GBaker/MedQA-USMLE-4-options", split=split)
    samples = []
    for i, row in enumerate(ds):
        options = {
            "A": row["options"]["A"],
            "B": row["options"]["B"],
            "C": row["options"]["C"],
            "D": row["options"]["D"],
        }
        samples.append({
            "id": f"medqa_{i}",
            "dataset": "medqa",
            "context": row.get("meta_info", ""),
            "question": row["question"],
            "answer": row["answer_idx"],
            "options": options,
        })
    random.seed(seed)
    return random.sample(samples, min(sample_size, len(samples)))


def _load_medmcqa(split: str, sample_size: int, seed: int) -> list[dict]:
    ds = load_dataset("medmcqa", split=split)
    label_map = {0: "A", 1: "B", 2: "C", 3: "D"}
    samples = []
    for i, row in enumerate(ds):
        options = {
            "A": row["opa"],
            "B": row["opb"],
            "C": row["opc"],
            "D": row["opd"],
        }
        samples.append({
            "id": f"medmcqa_{i}",
            "dataset": "medmcqa",
            "context": row.get("exp", ""),
            "question": row["question"],
            "answer": label_map[row["cop"]],
            "options": options,
        })
    random.seed(seed)
    return random.sample(samples, min(sample_size, len(samples)))


LOADERS = {
    "pubmedqa": _load_pubmedqa,
    "medqa": _load_medqa,
    "medmcqa": _load_medmcqa,
}


def load_datasets(config: dict, seed: int = 42) -> list[dict]:
    all_samples = []
    for name, cfg in config["datasets"].items():
        print(f"Loading {name}...")
        loader = LOADERS[name]
        samples = loader(cfg.get("split", "test"), cfg["sample_size"], seed)
        all_samples.extend(samples)
        print(f"  Loaded {len(samples)} samples from {name}")
    print(f"Total samples: {len(all_samples)}")
    return all_samples


def save_dataset(samples: list[dict], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]
