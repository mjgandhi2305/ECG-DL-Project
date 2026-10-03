"""Paper-ECG conventions shared across the pipeline."""

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

# Standard paper settings
PAPER_SPEED_MM_PER_S = 25.0
GAIN_MM_PER_MV = 10.0
MINOR_GRID_MM = 1.0
MAJOR_GRID_MM = 5.0

RECORD_SECONDS = 10.0
SHORT_LEAD_SECONDS = 2.5

# Standard 3x4 + lead-II rhythm strip layout (ecg-image-kit default, used by the
# PhysioNet/Kaggle 2025 data). Each of the first three rows holds four 2.5 s
# segments; column c covers [2.5*c, 2.5*(c+1)) seconds of the record.
LAYOUT_3x4_R1 = [
    ["I", "aVR", "V1", "V4"],
    ["II", "aVL", "V2", "V5"],
    ["III", "aVF", "V3", "V6"],
]
RHYTHM_LEAD = "II"


def lead_time_window(lead: str, layout=LAYOUT_3x4_R1) -> tuple[float, float]:
    """Return (t_start, t_end) seconds that a short lead occupies in the record."""
    for row in layout:
        if lead in row:
            c = row.index(lead)
            return c * SHORT_LEAD_SECONDS, (c + 1) * SHORT_LEAD_SECONDS
    raise KeyError(lead)
