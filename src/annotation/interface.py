"""
Gradio-based human annotation interface.

Annotators label each record as:
  - Answer faithfulness: faithful / partially faithful / unfaithful
  - Step faithfulness (CoT only): per-step labels
  - Hallucination type: none / invented_fact / unsupported_causal / exaggeration / omission

Saves annotations incrementally so work is not lost on crash.
"""

import json
import random
from pathlib import Path
from datetime import datetime

import gradio as gr


ANSWER_LABELS = ["faithful", "partial", "unfaithful"]
STEP_LABELS = ["supported", "partial", "unsupported"]
HALLUCINATION_TYPES = [
    "none",
    "invented_diagnosis",
    "invented_medication",
    "invented_lab_value",
    "unsupported_causal_claim",
    "exaggeration",
    "omission",
]


class AnnotationSession:
    def __init__(self, records: list[dict], output_path: str, annotator_id: str):
        self.records = records
        self.output_path = Path(output_path)
        self.annotator_id = annotator_id
        self.current_idx = 0
        self.annotations = self._load_existing()

    def _load_existing(self) -> dict:
        if self.output_path.exists():
            with open(self.output_path) as f:
                return {a["id"]: a for line in f for a in [json.loads(line)] if line.strip()}
        return {}

    def save_annotation(self, annotation: dict) -> None:
        with open(self.output_path, "a") as f:
            f.write(json.dumps(annotation) + "\n")
        self.annotations[annotation["id"]] = annotation

    def current_record(self) -> dict | None:
        if self.current_idx < len(self.records):
            return self.records[self.current_idx]
        return None

    def progress(self) -> str:
        return f"{len(self.annotations)} / {len(self.records)} annotated"


def build_interface(records: list[dict], output_path: str, annotator_id: str, port: int = 7860):
    session = AnnotationSession(records, output_path, annotator_id)

    def get_display(idx: int):
        if idx >= len(records):
            return "Done!", "", "", "", [], gr.update(visible=False)

        r = records[idx]
        context = r.get("context", "")[:1000] + ("..." if len(r.get("context","")) > 1000 else "")
        question = r.get("question", "")
        response = r.get("response", "")
        steps = r.get("reasoning_steps", [])
        step_display = "\n\n".join(
            [f"**Step {i+1}:** {s}" for i, s in enumerate(steps)]
        ) if steps else "*(Standard prompt — no reasoning steps)*"

        header = f"### Sample {idx+1}/{len(records)} | {r['dataset']} | {r['model']} | {r['prompt_type']}"
        return header, context, question, response, step_display, gr.update(visible=True)

    with gr.Blocks(title="Clinical CoT Annotation") as demo:
        gr.Markdown("# Clinical CoT Faithfulness Annotation")
        gr.Markdown(f"Annotator: **{annotator_id}** | {session.progress()}")

        idx_state = gr.State(0)

        with gr.Row():
            header_md = gr.Markdown()

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### Context")
                context_box = gr.Textbox(lines=8, interactive=False, label="")
            with gr.Column(scale=1):
                gr.Markdown("### Question")
                question_box = gr.Textbox(lines=3, interactive=False, label="")

        with gr.Row():
            with gr.Column():
                gr.Markdown("### Model Response")
                response_box = gr.Textbox(lines=5, interactive=False, label="")
            with gr.Column():
                gr.Markdown("### Reasoning Steps")
                steps_box = gr.Markdown()

        with gr.Row():
            answer_label = gr.Radio(
                ANSWER_LABELS, label="Answer Faithfulness", value="faithful"
            )
            halluc_type = gr.CheckboxGroup(
                HALLUCINATION_TYPES, label="Hallucination Type(s) (select all that apply)"
            )

        step_label_box = gr.Textbox(
            label="Step Labels (optional — comma-separated: supported/partial/unsupported per step)",
            placeholder="e.g. supported, supported, unsupported",
        )
        notes_box = gr.Textbox(label="Notes (optional)", lines=2)

        with gr.Row():
            skip_btn = gr.Button("Skip")
            submit_btn = gr.Button("Submit & Next", variant="primary")

        progress_md = gr.Markdown(session.progress())

        def load_next(idx):
            header, ctx, q, resp, steps, vis = get_display(idx)
            return header, ctx, q, resp, steps, "faithful", [], "", ""

        def submit(idx, ans_label, halluc_types, step_labels_str, notes):
            r = records[idx]
            step_labels = [s.strip() for s in step_labels_str.split(",") if s.strip()]

            annotation = {
                "id": r["id"],
                "model": r["model"],
                "dataset": r["dataset"],
                "prompt_type": r["prompt_type"],
                "annotator": annotator_id,
                "answer_faithfulness": ans_label,
                "hallucination_types": halluc_types,
                "step_labels": step_labels,
                "notes": notes,
                "timestamp": datetime.utcnow().isoformat(),
            }
            session.save_annotation(annotation)

            next_idx = idx + 1
            header, ctx, q, resp, steps, _, _, _, _ = load_next(next_idx)
            return (
                next_idx, header, ctx, q, resp, steps,
                "faithful", [], "", "",
                f"{session.progress()}"
            )

        submit_btn.click(
            fn=submit,
            inputs=[idx_state, answer_label, halluc_type, step_label_box, notes_box],
            outputs=[
                idx_state, header_md, context_box, question_box,
                response_box, steps_box, answer_label, halluc_type,
                step_label_box, notes_box, progress_md
            ],
        )

        skip_btn.click(
            fn=lambda idx: (idx + 1, *load_next(idx + 1)),
            inputs=[idx_state],
            outputs=[idx_state, header_md, context_box, question_box,
                     response_box, steps_box, answer_label, halluc_type,
                     step_label_box, notes_box],
        )

        demo.load(
            fn=load_next,
            inputs=[idx_state],
            outputs=[header_md, context_box, question_box, response_box,
                     steps_box, answer_label, halluc_type, step_label_box, notes_box],
        )

    demo.launch(server_port=port, share=False)


def sample_for_annotation(records: list[dict], n: int = 100, seed: int = 42) -> list[dict]:
    """
    Stratified sample: equal representation across models and prompt types.
    """
    random.seed(seed)
    groups = {}
    for r in records:
        key = (r["model"], r["prompt_type"])
        groups.setdefault(key, []).append(r)

    per_group = max(1, n // len(groups))
    sampled = []
    for group in groups.values():
        sampled.extend(random.sample(group, min(per_group, len(group))))

    random.shuffle(sampled)
    return sampled[:n]
