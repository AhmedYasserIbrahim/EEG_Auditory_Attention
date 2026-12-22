"""Experiment 2: frozen Universal Brain Model features vs the 1-9 Hz EEG,
both cut into the same half-second pieces and decoded with the same ridge.

Usage, from the repository root:
    python scripts/run_meta_frozen.py

Each subject's result is appended to the CSV as soon as it finishes.
Rerunning skips subjects already in the CSV.
"""
import csv
import logging
import sys
import time
import warnings
from pathlib import Path

import mat73
import mne
import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# ---- quieter output
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("neuralset").setLevel(logging.WARNING)
mne.set_log_level("WARNING")
try:
    from loguru import logger
    logger.disable("vector_quantize_pytorch")
except ImportError:
    pass

from aad.audio import load_envelopes
from aad.decoder import downsample
from aad.evaluate import window_accuracy
from aad.meta import build_feat_data, eeg_pieces, load_frozen, ridge_cv_pieces
from aad.preprocess import filter_envelopes, prepare_subject

DATA_DIR = ROOT / "data" / "KU_Dataset"
DERIVED = ROOT / "data" / "derived"
ENV_FILE = DERIVED / "envelopes_1-9Hz_200Hz.npz"
OUT_CSV = ROOT / "results" / "meta_frozen_8s.csv"
MODEL_SIZE = "xtiny"
SUBJECTS = [f"S{i}" for i in range(1, 17)]
WIN_S = 8

FIELDS = ["subject",
          "meta_r_att", "meta_r_unatt", "meta_correct", "meta_windows", "meta_acc",
          "eeg_r_att", "eeg_r_unatt", "eeg_correct", "eeg_windows", "eeg_acc",
          "minutes"]


def summarise(results):
    correct, total, _ = window_accuracy(results, win_s=WIN_S)
    return {
        "r_att": float(np.mean([r["r_att"] for r in results])),
        "r_unatt": float(np.mean([r["r_unatt"] for r in results])),
        "correct": correct,
        "windows": total,
        "acc": correct / total,
    }


def done_subjects():
    if not OUT_CSV.exists():
        return set()
    with open(OUT_CSV, newline="") as f:
        return {row["subject"] for row in csv.DictReader(f)}


def append_row(row):
    OUT_CSV.parent.mkdir(exist_ok=True)
    new_file = not OUT_CSV.exists()
    with open(OUT_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def main():
    # Envelopes: load the saved file from the notebook, or compute and save
    if ENV_FILE.exists():
        envelopes_filt = dict(np.load(ENV_FILE))
    else:
        envelopes_filt = filter_envelopes(load_envelopes(DATA_DIR / "stimuli"))
        DERIVED.mkdir(parents=True, exist_ok=True)
        np.savez(ENV_FILE, **envelopes_filt)

    processor, encoder = load_frozen(MODEL_SIZE)

    todo = [s for s in SUBJECTS if s not in done_subjects()]
    print(f"{len(todo)} subjects to run, results go to {OUT_CSV}")

    for subj in tqdm(todo, desc="Subjects"):
        t0 = time.time()
        mat_path = DATA_DIR / f"{subj}.mat"

        # 1. Meta features (cached per subject; S1 reuses the notebook's file)
        feat_data = build_feat_data(mat73.loadmat(mat_path), envelopes_filt,
                                    processor, encoder,
                                    cache_file=DERIVED / f"ubm_{MODEL_SIZE}_{subj}.pkl")

        # 2. Same pieces with the baseline's 1-9 Hz EEG
        base = {d["trial_id"]: d for d in downsample(prepare_subject(mat_path, envelopes_filt))}
        check_data = eeg_pieces(feat_data, base)

        # 3. Same decoder on both
        meta = summarise(ridge_cv_pieces(feat_data))
        eeg = summarise(ridge_cv_pieces(check_data))

        row = {"subject": subj, "minutes": round((time.time() - t0) / 60, 1)}
        row.update({f"meta_{k}": v for k, v in meta.items()})
        row.update({f"eeg_{k}": v for k, v in eeg.items()})
        append_row(row)
        tqdm.write(f"{subj:>4} | Meta r {meta['r_att']:.3f}, {meta['acc']:.1%} | "
                   f"EEG r {eeg['r_att']:.3f}, {eeg['acc']:.1%} | {row['minutes']} min")

    # Summary over all subjects in the CSV
    with open(OUT_CSV, newline="") as f:
        rows = list(csv.DictReader(f))
    meta_acc = np.array([float(r["meta_acc"]) for r in rows])
    eeg_acc = np.array([float(r["eeg_acc"]) for r in rows])
    print(f"\n{len(rows)} subjects | 8 s accuracy: Meta {meta_acc.mean():.1%}, "
          f"EEG pieces {eeg_acc.mean():.1%}")
    if len(rows) >= 6:
        from scipy.stats import wilcoxon
        stat, p = wilcoxon(meta_acc, eeg_acc)
        print(f"Wilcoxon signed-rank, Meta vs EEG pieces: W = {stat:.1f}, p = {p:.4f}")


if __name__ == "__main__":
    main()