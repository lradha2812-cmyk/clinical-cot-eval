"""
Merge annotations from multiple annotators, compute Cohen's Kappa,
and attach human_faithfulness scores back to the main records.

Usage:
  python scripts/merge_annotations.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.datasets.loader import load_jsonl, save_dataset
from src.analysis.statistics import compute_kappa

LABEL_TO_SCORE = {"faithful": 1.0, "partial": 0.5, "unfaithful": 0.0}


def main():
    with open("config.yaml") as f:
        config = yaml.safe_load(f)

    results_dir = Path(config["paths"]["results"])
    ann_files = list(results_dir.glob("annotations_*.jsonl"))

    if not ann_files:
        print("No annotation files found. Run run_annotation.py first.")
        sys.exit(1)

    print(f"Found {len(ann_files)} annotator file(s): {[f.name for f in ann_files]}")

    # Load all annotations indexed by record id
    all_anns: dict[str, dict[str, dict]] = {}
    for f in ann_files:
        annotator = f.stem.replace("annotations_", "")
        for ann in load_jsonl(str(f)):
            all_anns.setdefault(ann["id"], {})[annotator] = ann

    # Compute inter-rater agreement if two annotators
    annotators = list({a for anns in all_anns.values() for a in anns})
    if len(annotators) == 2:
        shared_ids = [id_ for id_, anns in all_anns.items() if len(anns) == 2]
        a1_labels = [all_anns[id_][annotators[0]]["answer_faithfulness"] for id_ in shared_ids]
        a2_labels = [all_anns[id_][annotators[1]]["answer_faithfulness"] for id_ in shared_ids]
        kappa = compute_kappa(a1_labels, a2_labels)
        print(f"\nInter-rater Cohen's Kappa ({annotators[0]} vs {annotators[1]}): {kappa:.3f}")
        if kappa >= 0.8:
            print("  Excellent agreement")
        elif kappa >= 0.6:
            print("  Moderate agreement")
        else:
            print("  Weak agreement — consider reviewing annotation guidelines")

    # Average scores across annotators for each record
    merged = []
    for id_, anns in all_anns.items():
        scores = [LABEL_TO_SCORE[a["answer_faithfulness"]] for a in anns.values()]
        avg_score = sum(scores) / len(scores)
        label = "faithful" if avg_score >= 0.75 else ("partial" if avg_score >= 0.4 else "unfaithful")
        merged.append({
            "id": id_,
            "human_faithfulness": avg_score,
            "human_label": label,
            "annotator_count": len(anns),
            "hallucination_types": list({
                t for a in anns.values() for t in a.get("hallucination_types", [])
            }),
        })

    out_path = results_dir / "human_annotations.jsonl"
    save_dataset(merged, str(out_path))
    print(f"\nMerged {len(merged)} annotations saved to {out_path}")

    # Attach to main records
    main_path = results_dir / "with_judge.jsonl"
    if not main_path.exists():
        main_path = results_dir / "with_nli.jsonl"

    if main_path.exists():
        human_map = {m["id"]: m for m in merged}
        records = load_jsonl(str(main_path))
        updated = []
        for r in records:
            h = human_map.get(r["id"], {})
            updated.append({
                **r,
                "human_faithfulness": h.get("human_faithfulness"),
                "human_label": h.get("human_label"),
            })
        final_path = results_dir / "final_records.jsonl"
        save_dataset(updated, str(final_path))
        print(f"Final records with human scores saved to {final_path}")


if __name__ == "__main__":
    main()
