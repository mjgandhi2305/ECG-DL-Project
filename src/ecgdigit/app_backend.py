"""Backend for the app: digitise a photo, classify the result, build outputs and exports.

Artefacts folder layout (produced by training + export; not committed):
    model.onnx                 segmentation (2-channel), or model_ts.pt (TorchScript)
    canonical/template.png     page template + canonical_layout.json
    classifier.onnx            PTB-XL classifier on layout-masked 100 Hz input
    classifier.json            {"classes": [...], "thresholds": {...}}
"""

from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .classify.ptbxl import CLASSES, apply_layout
from .constants import LEADS
from .pipeline import Canonical, Digitiser, Result
from .quality import summary

ALERT_TEXT = {
    "NORM": "Normal ECG",
    "MI": "Possible myocardial infarction",
    "STTC": "ST/T changes",
    "CD": "Conduction disturbance",
    "HYP": "Hypertrophy",
    "AFIB": "Atrial fibrillation",
}
STATUS_COLOUR = {"ok": (40, 160, 40), "check": (0, 165, 255), "unreadable": (40, 40, 220)}  # BGR


def _onnx_session(path: Path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


@dataclass
class Analysis:
    result: Result
    probs: dict[str, float]
    alerts: list[str]
    message: str


class ECGApp:
    def __init__(self, artifacts: str | Path):
        art = Path(artifacts)
        from .segment.infer import predict_page, predict_page_onnx

        if (art / "model.onnx").exists():
            seg = _onnx_session(art / "model.onnx")
            predict = lambda rgb: predict_page_onnx(seg, rgb)  # noqa: E731
        else:
            import torch

            ts = torch.jit.load(str(art / "model_ts.pt"), map_location="cpu").eval()
            predict = lambda rgb: predict_page(ts, rgb)  # noqa: E731
        from .quality import QualityModel

        qm = QualityModel(art / "quality_model.json") if (art / "quality_model.json").exists() else None
        # generic mode (any layout): YOLO lead/pulse/name detector + name reader + LeadNet, if present
        detector, lead_model, device = None, None, "cpu"
        if (art / "yolo.pt").exists():
            import torch

            from .layout.yolo import LayoutDetector
            from .segment.leadnet import build_leadnet

            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            reader = art / "name_reader.pt"
            detector = LayoutDetector(art / "yolo.pt", reader if reader.exists() else None, device=device)
            if (art / "leadnet.pt").exists():
                lead_model = build_leadnet(pretrained=False)
                lead_model.load_state_dict(torch.load(art / "leadnet.pt", map_location="cpu")["model"])
                lead_model = lead_model.eval().to(device)
        # Optional second opinion for the quality flags: SegFormer's disagreement with U-Net gives
        # each lead a predicted SNR (calibrated AUROC 0.867 vs 0.839 single-model). The signal
        # itself still comes from U-Net (ensemble_signal="first").
        predictors = [predict]
        if (art / "segformer_ts.pt").exists():
            import torch

            dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            segformer = torch.jit.load(str(art / "segformer_ts.pt"), map_location=dev).eval()
            predictors.append(lambda rgb: predict_page(segformer, rgb, device=dev))
        self.digitiser = Digitiser(predictors, Canonical.load(art / "canonical"), quality_model=qm,
                                   layout_detector=detector, lead_model=lead_model, device=device)
        self.clf = _onnx_session(art / "classifier.onnx") if (art / "classifier.onnx").exists() else None
        meta = art / "classifier.json"
        self.clf_meta = json.loads(meta.read_text()) if meta.exists() else {"classes": CLASSES, "thresholds": {}}

    def classifier_input(self, res: Result) -> np.ndarray:
        """Digitised leads -> (1, 12, 1000) layout-masked 100 Hz array."""
        x = np.zeros((12, 1000), np.float32)
        for l, sig in res.signals.items():
            if l not in LEADS:  # unnamed lead from generic mode
                continue
            tr = res.traces[l]
            # generic-mode time offsets can overshoot the 10 s window by a sample
            i0, i1 = max(0, int(round(tr.t0 * 100))), min(1000, int(round(tr.t1 * 100)))
            if i1 <= i0:
                continue
            src_t = tr.t0 + np.arange(sig.size) / res.fs
            x[LEADS.index(l), i0:i1] = np.interp(np.arange(i0, i1) / 100.0, src_t, sig)
        return apply_layout(x)[None]

    def analyse(self, img_bgr: np.ndarray, fs: int = 500, mode: str = "template") -> Analysis:
        res = self.digitiser(img_bgr, fs=fs, mode=mode)
        probs, alerts = {}, []
        if self.clf is not None:
            logits = self.clf.run(None, {self.clf.get_inputs()[0].name: self.classifier_input(res)})[0][0]
            p = 1 / (1 + np.exp(-logits))
            probs = {c: float(v) for c, v in zip(self.clf_meta["classes"], p)}
            thr = self.clf_meta.get("thresholds", {})
            alerts = [f"{ALERT_TEXT[c]} (p = {probs[c]:.2f})" for c in self.clf_meta["classes"]
                      if c != "NORM" and probs[c] >= thr.get(c, 0.5)]
            unreadable = [l for l, q in res.quality.items() if q.status == "unreadable"]
            if unreadable and alerts:
                alerts.append(f"Interpret with care: {', '.join(unreadable)} unreadable")
        return Analysis(res, probs, alerts, summary(res.quality))

    # ------------------------------------------------------------------ outputs
    @staticmethod
    def overlay(res: Result) -> np.ndarray:
        """Rectified page with each lead's extracted trace drawn in its quality colour (RGB)."""
        img = res.rectified.copy()
        g = {}
        for lg in res.geom.leads:  # a lead printed twice (short + rhythm strip): draw the longer copy
            if lg.lead not in g or lg.t1 - lg.t0 > g[lg.lead].t1 - g[lg.lead].t0:
                g[lg.lead] = lg
        ppmm = res.geom.px_per_mm
        for l, sig in res.signals.items():
            tr = res.traces[l]
            if tr.x_px is not None:  # the extracted path itself, in page pixels
                xs, ys = tr.x_px, tr.y_px
            else:
                lg = g[l]
                px_per_s = (lg.x1 - lg.x0) / (lg.t1 - lg.t0)  # the lead's own time scale
                base = lg.baseline_y if lg.baseline_y is not None else 0.5 * (lg.y0 + lg.y1)
                xs = lg.x0 + np.arange(sig.size) / res.fs * px_per_s
                ys = base - (sig - np.median(sig)) * 10 * ppmm
            pts = np.stack([xs, ys], 1).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(img, [pts], False, STATUS_COLOUR[res.quality[l].status], 2, cv2.LINE_AA)
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    @staticmethod
    def plot(res: Result):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = [l for l in LEADS if l in res.traces] + [l for l in res.traces if l not in LEADS]
        fig, axes = plt.subplots(len(names), 1, figsize=(12, 1.15 * len(names) + 1), sharex=True, squeeze=False)
        axes = axes[:, 0]
        for ax, l in zip(axes, names):
            tr = res.traces[l]
            t = tr.t0 + np.arange(tr.signal_mv.size) / res.fs
            q = res.quality[l].status
            colour = {"ok": "k", "check": "tab:orange", "unreadable": "tab:red"}[q]
            ax.plot(t, tr.signal_mv, lw=0.8, color=colour)
            ax.set_ylabel(f"{l} ({tr.t1 - tr.t0:.1f} s)", rotation=0, ha="right", va="center")
            ax.set_xlim(0, 10)
            ax.grid(alpha=0.3)
        axes[-1].set_xlabel("time (s)")
        fig.tight_layout()
        return fig

    @staticmethod
    def quality_table(res: Result) -> pd.DataFrame:
        return pd.DataFrame([{"lead": l, "status": q.status,
                              "P(unreliable)": None if q.p_unreliable is None else round(q.p_unreliable, 2),
                              "coverage": round(q.coverage, 2), "confidence": round(q.mean_conf, 2),
                              "notes": "; ".join(q.reasons)}
                             for l, q in res.quality.items()])

    @staticmethod
    def to_csv(res: Result, path: str | Path) -> Path:
        """One column per lead on a common 10 s time base; NaN outside each lead's printed window."""
        n = int(round(10 * res.fs))
        df = pd.DataFrame({"time_s": np.arange(n) / res.fs})
        for l in [l for l in LEADS if l in res.traces] + [l for l in res.traces if l not in LEADS]:
            col = np.full(n, np.nan)
            tr = res.traces[l]
            i0 = int(round(tr.t0 * res.fs))
            col[i0:i0 + tr.signal_mv.size] = tr.signal_mv[: n - i0]
            df[l] = col
        df.to_csv(path, index=False, float_format="%.4f")
        return Path(path)

    @staticmethod
    def to_wfdb_zip(res: Result, path: str | Path, record: str = "digitised") -> Path:
        """WFDB record (.hea/.dat), gaps as 0 mV, zipped."""
        import tempfile

        import wfdb

        n = int(round(10 * res.fs))
        sig = np.zeros((n, 12))
        for k, l in enumerate(LEADS):
            if l not in res.traces:
                continue
            tr = res.traces[l]
            i0 = int(round(tr.t0 * res.fs))
            sig[i0:i0 + tr.signal_mv.size, k] = tr.signal_mv[: n - i0]
        with tempfile.TemporaryDirectory() as tmp:
            wfdb.wrsamp(record, fs=res.fs, units=["mV"] * 12, sig_name=LEADS, p_signal=sig, fmt=["16"] * 12,
                        write_dir=tmp)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                for ext in ("hea", "dat"):
                    z.write(Path(tmp) / f"{record}.{ext}", f"{record}.{ext}")
        Path(path).write_bytes(buf.getvalue())
        return Path(path)
