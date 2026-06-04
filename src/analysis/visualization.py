"""
All publication-ready figures for the paper.
Saves PNG + PDF versions to results/figures/.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns


PALETTE = sns.color_palette("colorblind")
FIGSIZE = (10, 6)


def setup():
    sns.set_theme(style="whitegrid", font_scale=1.2)
    plt.rcParams["figure.dpi"] = 150


def save(fig: plt.Figure, name: str, out_dir: str) -> None:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out_dir}/{name}.png", bbox_inches="tight")
    fig.savefig(f"{out_dir}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {name}")


def plot_faithfulness_by_model(df: pd.DataFrame, out_dir: str) -> None:
    """Bar chart: mean faithfulness per model, grouped by prompt type."""
    setup()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ax, metric, title in zip(
        axes,
        ["nli_faithfulness", "judge_faithfulness"],
        ["NLI Faithfulness", "LLM Judge Faithfulness"],
    ):
        if metric not in df.columns:
            continue
        summary = df.groupby(["model", "prompt_type"])[metric].mean().reset_index()
        sns.barplot(data=summary, x="model", y=metric, hue="prompt_type",
                    palette=PALETTE, ax=ax)
        ax.set_title(title)
        ax.set_xlabel("Model")
        ax.set_ylabel("Mean Faithfulness Score")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=30)

    fig.suptitle("Faithfulness by Model and Prompting Strategy", fontsize=14, y=1.02)
    save(fig, "faithfulness_by_model", out_dir)


def plot_accuracy_vs_faithfulness(df: pd.DataFrame, out_dir: str) -> None:
    """Scatter: answer accuracy vs reasoning faithfulness per model."""
    setup()
    if "exact_match" not in df.columns or "nli_faithfulness" not in df.columns:
        return

    summary = df.groupby("model").agg(
        accuracy=("exact_match", "mean"),
        faithfulness=("nli_faithfulness", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(8, 6))
    colors = PALETTE[:len(summary)]

    for i, row in summary.iterrows():
        ax.scatter(row["accuracy"], row["faithfulness"], s=200, color=colors[i], zorder=3)
        ax.annotate(row["model"], (row["accuracy"], row["faithfulness"]),
                    textcoords="offset points", xytext=(8, 4), fontsize=10)

    ax.axhline(y=0.5, color="gray", linestyle="--", alpha=0.5, label="Faithfulness threshold")
    ax.axvline(x=0.5, color="gray", linestyle=":", alpha=0.5, label="Accuracy threshold")
    ax.set_xlabel("Answer Accuracy (Exact Match)")
    ax.set_ylabel("Mean NLI Faithfulness")
    ax.set_title("Accuracy vs. Faithfulness: Are Correct Answers Always Faithful?")
    ax.legend()
    save(fig, "accuracy_vs_faithfulness", out_dir)


def plot_cot_vs_standard(df: pd.DataFrame, out_dir: str) -> None:
    """Paired plot: CoT vs standard faithfulness per model."""
    setup()
    if "nli_faithfulness" not in df.columns:
        return

    cot = df[df["prompt_type"] == "cot"].groupby("model")["nli_faithfulness"].mean()
    std = df[df["prompt_type"] == "standard"].groupby("model")["nli_faithfulness"].mean()

    models = sorted(set(cot.index) & set(std.index))
    x = np.arange(len(models))
    width = 0.35

    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.bar(x - width / 2, [std[m] for m in models], width, label="Standard", color=PALETTE[0])
    ax.bar(x + width / 2, [cot[m] for m in models], width, label="CoT", color=PALETTE[1])

    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=20)
    ax.set_ylabel("Mean NLI Faithfulness")
    ax.set_ylim(0, 1)
    ax.set_title("Chain-of-Thought vs Standard Prompting: Faithfulness Comparison")
    ax.legend()
    save(fig, "cot_vs_standard", out_dir)


def plot_hallucination_types(human_annotations: list[dict], out_dir: str) -> None:
    """Bar chart of hallucination type frequency from human annotations."""
    setup()
    type_counts: dict[str, int] = {}
    for ann in human_annotations:
        for t in ann.get("hallucination_types", []):
            type_counts[t] = type_counts.get(t, 0) + 1

    if not type_counts:
        return

    df_types = pd.DataFrame(
        sorted(type_counts.items(), key=lambda x: -x[1]),
        columns=["type", "count"]
    )

    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.barplot(data=df_types, x="count", y="type", palette="Reds_r", ax=ax)
    ax.set_xlabel("Frequency")
    ax.set_ylabel("Hallucination Type")
    ax.set_title("Distribution of Hallucination Types (Human Annotation)")
    save(fig, "hallucination_types", out_dir)


def plot_metric_agreement_heatmap(df: pd.DataFrame, out_dir: str) -> None:
    """Correlation heatmap between NLI, LLM judge, and human faithfulness."""
    setup()
    cols = [c for c in ["nli_faithfulness", "judge_faithfulness", "human_faithfulness"]
            if c in df.columns]
    if len(cols) < 2:
        return

    corr = df[cols].corr(method="spearman")
    labels = {
        "nli_faithfulness": "NLI Score",
        "judge_faithfulness": "LLM Judge",
        "human_faithfulness": "Human Label",
    }
    corr.index = [labels.get(c, c) for c in corr.index]
    corr.columns = [labels.get(c, c) for c in corr.columns]

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn",
                vmin=-1, vmax=1, ax=ax, square=True)
    ax.set_title("Spearman Correlation: Automated vs Human Faithfulness Metrics")
    save(fig, "metric_agreement_heatmap", out_dir)


def plot_step_faithfulness_distribution(df: pd.DataFrame, out_dir: str) -> None:
    """Distribution of per-step faithfulness scores for CoT responses."""
    setup()
    cot_df = df[df["prompt_type"] == "cot"].copy()
    if cot_df.empty or "nli_step_scores" not in cot_df.columns:
        return

    step_scores = []
    for _, row in cot_df.iterrows():
        for step_score in row.get("nli_step_scores", []):
            step_scores.append({
                "model": row["model"],
                "faithfulness": step_score.get("faithfulness", 0.5),
            })

    if not step_scores:
        return

    step_df = pd.DataFrame(step_scores)
    fig, ax = plt.subplots(figsize=FIGSIZE)
    sns.violinplot(data=step_df, x="model", y="faithfulness",
                   palette=PALETTE, inner="box", ax=ax)
    ax.set_ylabel("Step-Level Faithfulness Score")
    ax.set_xlabel("Model")
    ax.set_title("Distribution of Reasoning Step Faithfulness (CoT Prompts)")
    ax.tick_params(axis="x", rotation=20)
    save(fig, "step_faithfulness_distribution", out_dir)


def generate_all_figures(records: list[dict], human_annotations: list[dict], out_dir: str) -> None:
    df = pd.DataFrame(records)
    print("Generating figures...")
    plot_faithfulness_by_model(df, out_dir)
    plot_accuracy_vs_faithfulness(df, out_dir)
    plot_cot_vs_standard(df, out_dir)
    plot_hallucination_types(human_annotations, out_dir)
    plot_metric_agreement_heatmap(df, out_dir)
    plot_step_faithfulness_distribution(df, out_dir)
    print(f"All figures saved to {out_dir}")
