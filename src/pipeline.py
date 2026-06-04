"""
Main pipeline: runs all steps in sequence.
Each step saves its output so the pipeline can be resumed at any point.
"""

import json
from pathlib import Path

import yaml

from src.datasets.loader import load_datasets, save_dataset, load_jsonl
from src.inference.runner import run_all_inference
from src.evaluation.step_extractor import annotate_response
from src.evaluation.accuracy import compute_accuracy_metrics
from src.evaluation.nli_faithfulness import run_nli_evaluation
from src.evaluation.llm_judge import run_llm_judge
from src.analysis.statistics import run_full_analysis
from src.analysis.visualization import generate_all_figures


def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def step_dataset(config: dict) -> list[dict]:
    out = Path(config["paths"]["data_processed"]) / "dataset.jsonl"
    if out.exists():
        print(f"Dataset already exists at {out}, loading...")
        return load_jsonl(str(out))
    samples = load_datasets(config)
    save_dataset(samples, str(out))
    return samples


def step_inference(samples: list[dict], config: dict) -> list[dict]:
    out = Path(config["paths"]["results"]) / "responses_combined.jsonl"
    if out.exists():
        print(f"Inference output exists at {out}, loading...")
        return load_jsonl(str(out))

    run_all_inference(samples, config)

    response_dir = Path(config["paths"]["results"]) / "responses"
    all_records = []
    for f in response_dir.glob("*.jsonl"):
        all_records.extend(load_jsonl(str(f)))

    save_dataset(all_records, str(out))
    return all_records


def step_extract_steps(records: list[dict], config: dict) -> list[dict]:
    out = Path(config["paths"]["results"]) / "with_steps.jsonl"
    if out.exists():
        print(f"Step extraction exists at {out}, loading...")
        return load_jsonl(str(out))

    annotated = [annotate_response(r) for r in records]
    save_dataset(annotated, str(out))
    return annotated


def step_accuracy(records: list[dict], config: dict) -> list[dict]:
    out = Path(config["paths"]["results"]) / "with_accuracy.jsonl"
    if out.exists():
        print(f"Accuracy scores exist at {out}, loading...")
        return load_jsonl(str(out))

    result = compute_accuracy_metrics(records)
    scored = result["records"]
    save_dataset(scored, str(out))
    return scored


def step_nli(records: list[dict], config: dict) -> list[dict]:
    out = Path(config["paths"]["results"]) / "with_nli.jsonl"
    if out.exists():
        print(f"NLI scores exist at {out}, loading...")
        return load_jsonl(str(out))

    scored = run_nli_evaluation(
        records,
        model_id=config["evaluation"]["nli_model"],
        device=config["inference"]["device"],
    )
    save_dataset(scored, str(out))
    return scored


def step_llm_judge(records: list[dict], config: dict) -> list[dict]:
    out = Path(config["paths"]["results"]) / "with_judge.jsonl"
    if out.exists():
        print(f"Judge scores exist at {out}, loading...")
        return load_jsonl(str(out))

    judged = run_llm_judge(records, model_id=config["evaluation"]["llm_judge_model"])
    save_dataset(judged, str(out))
    return judged


def step_analysis(records: list[dict], config: dict) -> dict:
    return run_full_analysis(records, config["paths"]["results"])


def step_visualization(records: list[dict], config: dict) -> None:
    human_ann_path = Path(config["paths"]["results"]) / "human_annotations.jsonl"
    human_annotations = load_jsonl(str(human_ann_path)) if human_ann_path.exists() else []
    generate_all_figures(records, human_annotations, config["paths"]["figures"])


def run_pipeline(config_path: str = "config.yaml", skip_judge: bool = False) -> None:
    config = load_config(config_path)

    print("\n=== Step 1: Load Datasets ===")
    samples = step_dataset(config)

    print("\n=== Step 2: Run Inference ===")
    records = step_inference(samples, config)

    print("\n=== Step 3: Extract Reasoning Steps ===")
    records = step_extract_steps(records, config)

    print("\n=== Step 4: Compute Accuracy ===")
    records = step_accuracy(records, config)

    print("\n=== Step 5: NLI Faithfulness ===")
    records = step_nli(records, config)

    if not skip_judge:
        print("\n=== Step 6: LLM Judge ===")
        records = step_llm_judge(records, config)

    print("\n=== Step 7: Statistical Analysis ===")
    step_analysis(records, config)

    print("\n=== Step 8: Visualization ===")
    step_visualization(records, config)

    print("\n=== Pipeline complete ===")
    print(f"Results in: {config['paths']['results']}")
