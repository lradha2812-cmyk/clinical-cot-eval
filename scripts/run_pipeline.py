"""
Entry point: run the full pipeline.

Usage:
  python scripts/run_pipeline.py
  python scripts/run_pipeline.py --config config.yaml --skip-judge
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipeline import run_pipeline

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run clinical CoT faithfulness pipeline")
    parser.add_argument("--config", default="config.yaml", help="Path to config file")
    parser.add_argument("--skip-judge", action="store_true",
                        help="Skip LLM judge step (faster, uses only NLI)")
    args = parser.parse_args()
    run_pipeline(args.config, skip_judge=args.skip_judge)
