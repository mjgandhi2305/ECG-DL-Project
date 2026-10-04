"""Kaggle account selection for the project tools.

    ECG_KAGGLE_ACCOUNT=main    (default) mitengandhi: competition data, evaluation, ALL submissions
    ECG_KAGGLE_ACCOUNT=second  mjgandhi230305: extra compute only (synthetic data, LeadNet/YOLO training)

The main account's token is ~/.kaggle/access_token (the CLI default). The second account's
token lives in a separate file and is passed to each command through KAGGLE_API_TOKEN, so
the default is never overwritten.
"""

from __future__ import annotations

import os
from pathlib import Path

ACCOUNTS = {
    "main": {"user": "mitengandhi", "token_file": None},
    "second": {"user": "mjgandhi230305", "token_file": "~/.kaggle/access_token_teammate"},
}
ACCOUNT = os.environ.get("ECG_KAGGLE_ACCOUNT", "main")
if ACCOUNT not in ACCOUNTS:
    raise SystemExit(f"ECG_KAGGLE_ACCOUNT must be one of {list(ACCOUNTS)}")
USER = ACCOUNTS[ACCOUNT]["user"]


def kaggle_env() -> dict:
    env = dict(os.environ)
    tf = ACCOUNTS[ACCOUNT]["token_file"]
    if tf:
        env["KAGGLE_API_TOKEN"] = str(Path(tf).expanduser())
    return env
