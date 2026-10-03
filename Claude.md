1. ECG photo → digital ECG app

1. Problem
Billions of ECGs exist only as paper printouts, scans or photos, especially in hospitals in low- and middle-income countries. Doctors often share them as phone photos. Modern ECG diagnosis software and AI models need the digital signal, not a picture.

The app: take a phone photo of a paper ECG. It returns the 12-lead digital signal, a quality flag for each lead, and automated alerts (e.g., AFib, ST changes), and lets you export the signal.

1. Current Limitations

Rule-based digitisers break on real photos: perspective, folds, shadows, glare, stains and handwriting all confuse them.
The 2024 PhysioNet Challenge showed a large drop from synthetic images to real ones. That is why PhysioNet ran a Kaggle rerun in 2025 with fresh, real, damaged printouts.
Common failures:
Separating the trace from the gridlines at low contrast
Overlapping leads
The many different lead layouts
Recovering the voltage and time scale
Existing pipelines give no warning when a lead was digitised wrongly. They output a confident wrong signal.

1. Available Datasets

Dataset Approx. size Data type Access Kaggle-usable?
PhysioNet – Digitization of ECG Images (Kaggle, 2025) Multi-GB set of real printed, scanned and photographed ECGs with matching signals Images + time series kaggle.com/competitions/physionet-ecg-image-digitization Yes. Attach it directly (accept the competition rules)
PTB-XL 21,799 12-lead ECGs of 10 s each; ~2–3 GB Signals + diagnostic labels physionet.org/content/ptb-xl (open access) Yes
ecg-image-kit A generator, so unlimited data Realistic synthetic ECG images (creases, handwriting, rotation) made from real signals github.com/alphanumericslab/ecg-image-kit Yes. Generate images in CPU notebooks

1. Models / Technologies

Rectification: detect the paper's corners and grid, then flatten the photo with a homography plus thin-plate spline, or a DocTr-style transformer for curved paper.
Layout detection: YOLO or a DETR-style detector for the lead regions and the calibration pulse.
Trace segmentation: a U-Net or SegFormer that predicts the probability of each pixel being trace. Then extract the signal column by column (with Viterbi-style smoothing) and use the grid for scale.
Uncertainty per lead: ensemble disagreement or predicted SNR. The app says "re-take, lead V3 unreadable" instead of guessing.
Downstream check: a 1D-CNN or transformer classifier trained on PTB-XL. Show that diagnoses from the digitised signal match diagnoses from the original signal. This is the application-level proof that the app works.
Deployment: ONNX export, then a Gradio or Streamlit app (or a mobile app). Training takes about 10–15 GPU-hours.
