"""Run the linear baseline on every subject and save the results.

Usage, from the repository root:
    python scripts/run_baseline.py
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))          # lets Python find the aad package

from aad.audio import load_envelopes
from aad.decoder import cross_validate, downsample
from aad.evaluate import window_accuracy
from aad.preprocess import filter_envelopes, prepare_subject

DATA_DIR = ROOT / "data" / "KU_Dataset"
OUT_CSV = ROOT / "results" / "baseline_8s.csv"
SUBJECTS = [f"S{i}" for i in range(1, 17)]
WIN_S = 8


def main():
    print("Computing envelopes ...")
    envelopes_filt = filter_envelopes(load_envelopes(DATA_DIR / "stimuli"))

    rows = []
    for subj in SUBJECTS:
        t0 = time.time()
        data = prepare_subject(DATA_DIR / f"{subj}.mat", envelopes_filt)
        results = cross_validate(downsample(data))
        correct, total, _ = window_accuracy(results, win_s=WIN_S)
        rows.append({
            "subject": subj,
            "r_att": np.mean([r["r_att"] for r in results]),
            "r_unatt": np.mean([r["r_unatt"] for r in results]),
            "correct": correct,
            "windows": total,
            "accuracy": correct / total,
        })
        print(f"{subj:>4} | r_att {rows[-1]['r_att']:.3f} | r_unatt {rows[-1]['r_unatt']:.3f} | "
              f"{correct}/{total} = {correct / total:.1%} | {time.time() - t0:.0f} s")

    acc = np.array([r["accuracy"] for r in rows])
    print(f"\nMean {WIN_S} s accuracy over {len(rows)} subjects: "
          f"{acc.mean():.1%} (SD {acc.std(ddof=1) if len(acc) > 1 else 0:.1%})")

    OUT_CSV.parent.mkdir(exist_ok=True)
    with open(OUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", OUT_CSV)


if __name__ == "__main__":
    main()