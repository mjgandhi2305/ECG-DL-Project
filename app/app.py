"""Gradio app: phone photo of a paper ECG -> 12-lead digital signal, quality flags, alerts, export.

    python app/app.py --artifacts artifacts/app [--port 7860]
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecgdigit.app_backend import ECGApp  # noqa: E402

DISCLAIMER = ("Research prototype for a course project. Not a medical device. "
              "Do not use for clinical decisions.")


def build(app: ECGApp, examples: list[list] | None = None) -> gr.Blocks:
    """examples: optional [[image_path, fs, mode], ...] shown as one-click demos."""
    def run(image, fs, mode):
        if image is None:
            raise gr.Error("Upload a photo or scan of a 12-lead ECG first.")
        bgr = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        a = app.analyse(bgr, fs=int(fs), mode=mode.lower())
        out = Path(tempfile.mkdtemp())
        csv = app.to_csv(a.result, out / "ecg_digitised.csv")
        wf = app.to_wfdb_zip(a.result, out / "ecg_digitised_wfdb.zip")
        alerts = "\n".join(f"- {x}" for x in a.alerts) or "- No alerts above threshold"
        probs = {k: round(v, 3) for k, v in a.probs.items()} if a.probs else {}
        md = f"### {a.message}\n\n**Alerts**\n{alerts}\n\n_Rectification: {a.result.mode}_"
        return app.overlay(a.result), app.plot(a.result), app.quality_table(a.result), md, probs, [str(csv), str(wf)]

    with gr.Blocks(title="ECG photo to digital ECG") as demo:
        gr.Markdown("# ECG photo → digital 12-lead ECG\n" + DISCLAIMER)
        with gr.Row():
            with gr.Column(scale=1):
                img = gr.Image(label="ECG photo / scan", type="numpy")
                fs = gr.Dropdown([250, 500, 1000], value=500, label="Output sampling rate (Hz)")
                mode = gr.Radio(["Template", "Generic"], value="Template", label="Rectification",
                                info="Template: standard 3x4 + rhythm printout. Generic: any page with a grid.")
                btn = gr.Button("Digitise", variant="primary")
            with gr.Column(scale=2):
                summary = gr.Markdown()
                overlay = gr.Image(label="Rectified page with extracted traces (green ok / orange check / red unreadable)")
        plot = gr.Plot(label="Digitised leads")
        with gr.Row():
            table = gr.Dataframe(label="Per-lead quality")
            probs = gr.Label(label="Classifier probabilities (PTB-XL)", num_top_classes=6)
        files = gr.File(label="Export (CSV, WFDB)", file_count="multiple")
        if examples:
            gr.Examples(examples=examples, inputs=[img, fs, mode],
                        label="Examples: synthetic ECG pages generated from PTB-XL (CC-BY 4.0) with ecg-image-kit")
        btn.click(run, [img, fs, mode], [overlay, plot, table, summary, probs, files])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts/app")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build(ECGApp(a.artifacts)).launch(server_port=a.port)
