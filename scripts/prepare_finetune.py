"""Prepare the 8-second training examples of all 16 subjects for Experiment 3.

Usage, from the repository root:
    python scripts/prepare_finetune.py

Saves one file per subject in data/derived/finetune/.
Rerunning skips subjects that are already saved.
"""
import logging
import re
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

from universal_brain import load_processor
from aad.meta import attended_files, trial_envelopes, trial_to_raw

DATA_DIR = ROOT / "data" / "KU_Dataset"
ENV_FILE = ROOT / "data" / "derived" / "envelopes_1-9Hz_200Hz.npz"
OUT_DIR = ROOT / "data" / "derived" / "finetune"
SUBJECTS = [f"S{i}" for i in range(1, 17)]
FS, WIN_S = 200, 8                        # samples per second, seconds per example


def prepare(subj, envelopes_filt):
    """All 8 s examples of one subject, as a dictionary of arrays."""
    processor = load_processor("xtiny", device="eeg")    # new one per subject, frees memory
    mat = mat73.loadmat(DATA_DIR / f"{subj}.mat")
    ch_names = [ch["Label"][0] for ch in mat["trials"][0]["FileHeader"]["Channels"]]

    out = {k: [] for k in ["eeg", "env_att", "env_unatt", "story_part", "trial_id", "repetition"]}
    for trial in mat["trials"]:
        # EEG: Meta's preprocessing, back-to-back 8 s windows
        raw = trial_to_raw(trial, ch_names)
        n_win = int(raw.n_times / FS // WIN_S)
        inputs = processor(raw, starts=[i * float(WIN_S) for i in range(n_win)],
                           duration=float(WIN_S))
        out["eeg"].append(inputs["x"].numpy().astype(np.float16))    # half the disk space

        # Curves: same windows, 160 values each
        env_att, env_unatt = trial_envelopes(trial, envelopes_filt, n_win * 16)
        out["env_att"].append(env_att.reshape(n_win, 160).astype(np.float32))
        out["env_unatt"].append(env_unatt.reshape(n_win, 160).astype(np.float32))

        # Labels: needed to hold out a story part later
        part = int(re.search(r"part(\d)", attended_files(trial)[0]).group(1))
        out["story_part"].append(np.full(n_win, part))
        out["trial_id"].append(np.full(n_win, int(trial["TrialID"])))
        out["repetition"].append(np.full(n_win, bool(trial["repetition"])))

    data = {k: np.concatenate(v) for k, v in out.items()}
    data["positions"] = inputs["channel_positions"][0].numpy()       # (64, 3)
    return data


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    envelopes_filt = dict(np.load(ENV_FILE))
    todo = [s for s in SUBJECTS if not (OUT_DIR / f"{s}.npz").exists()]
    print(f"{len(todo)} subjects to prepare, files go to {OUT_DIR}")

    for subj in tqdm(todo, desc="Subjects"):
        t0 = time.time()
        data = prepare(subj, envelopes_filt)
        assert np.isfinite(data["eeg"]).all(), f"{subj}: missing or infinite EEG values"

        # Save under a temporary name first, so an interrupted save is never kept
        tmp = OUT_DIR / f"{subj}_tmp.npz"
        np.savez(tmp, **data)
        tmp.replace(OUT_DIR / f"{subj}.npz")
        tqdm.write(f"{subj:>4}: EEG {data['eeg'].shape}, {(time.time() - t0) / 60:.1f} min")

    print("Finished:", len([s for s in SUBJECTS if (OUT_DIR / f"{s}.npz").exists()]), "of 16 saved")


if __name__ == "__main__":
    main()