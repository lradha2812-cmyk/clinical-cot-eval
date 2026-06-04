"""
Launch the human annotation interface.

Usage:
  python scripts/run_annotation.py --annotator dr_smith
  python scripts/run_annotation.py --annotator dr_jones --n 50
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import yaml
from src.datasets.loader import load_jsonl
from src.annotation.interface import build_interface, sample_for_annotation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotator", required=True, help="Annotator identifier")
    parser.add_argument("--n", type=int, default=100, help="Number of samples to annotate")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    results_path = Path(config["paths"]["results"]) / "with_nli.jsonl"
    if not results_path.exists():
        print(f"ERROR: Run the pipeline first. Expected: {results_path}")
        sys.exit(1)

    records = load_jsonl(str(results_path))
    samples = sample_for_annotation(records, n=args.n)

    output_path = Path(config["paths"]["results"]) / f"annotations_{args.annotator}.jsonl"
    print(f"Annotating {len(samples)} samples. Saving to {output_path}")
    build_interface(samples, str(output_path), args.annotator, port=args.port)


if __name__ == "__main__":
    main()
