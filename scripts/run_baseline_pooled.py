"""Linear baseline trained on all 16 subjects together, scored per subject.

Usage, from the repository root:
    python scripts/run_baseline_pooled.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aad.audio import load_envelopes
from aad.decoder import downsample
from aad.evaluate import window_accuracy
from aad.pooled import cross_validate_pooled
from aad.preprocess import filter_envelopes, prepare_subject

DATA_DIR = ROOT / "data" / "KU_Dataset"
ENV_FILE = ROOT / "data" / "derived" / "envelopes_1-9Hz_200Hz.npz"
PER_SUBJECT_CSV = ROOT / "results" / "baseline_8s.csv"
OUT_CSV = ROOT / "results" / "baseline_pooled_8s.csv"
SUBJECTS = [f"S{i}" for i in range(1, 17)]
WIN_S = 8


def main():
    # Envelopes: the saved file from the notebook, or compute them
    if ENV_FILE.exists():
        envelopes_filt = dict(np.load(ENV_FILE))
    else:
        envelopes_filt = filter_envelopes(load_envelopes(DATA_DIR / "stimuli"))

    # All subjects, 1-9 Hz, downsampled to 20 Hz (about 50 MB each)
    all_data = {s: downsample(prepare_subject(DATA_DIR / f"{s}.mat", envelopes_filt))
                for s in tqdm(SUBJECTS, desc="Loading subjects")}

    results = cross_validate_pooled(all_data)

    rows = []
    for s in SUBJECTS:
        correct, total, _ = window_accuracy(results[s], win_s=WIN_S)
        rows.append({
            "subject": s,
            "r_att": np.mean([r["r_att"] for r in results[s]]),
            "r_unatt": np.mean([r["r_unatt"] for r in results[s]]),
            "correct": correct,
            "windows": total,
            "accuracy": correct / total,
        })
        print(f"{s:>4} | r_att {rows[-1]['r_att']:.3f} | {correct}/{total} = {correct / total:.1%}")

    OUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", OUT_CSV)

    # Mean accuracy next to the per-subject baseline
    pooled = np.array([r["accuracy"] for r in rows])
    with open(PER_SUBJECT_CSV, newline="") as f:
        own = {r["subject"]: float(r["accuracy"]) for r in csv.DictReader(f)}
    own = np.array([own[s] for s in SUBJECTS])
    print(f"\n8 s accuracy: pooled {pooled.mean():.1%}, per-subject {own.mean():.1%}")


if __name__ == "__main__":
    main()