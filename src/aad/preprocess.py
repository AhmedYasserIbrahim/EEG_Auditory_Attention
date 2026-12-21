"""Turn one subject's .mat file into filtered, aligned trials."""
import re

import mat73
import mne
import numpy as np
from scipy.signal import resample_poly

from .audio import FS_TARGET

BAND_LOW, BAND_HIGH = 1.0, 9.0
FILTER_KW = dict(sfreq=FS_TARGET, l_freq=BAND_LOW, h_freq=BAND_HIGH,
                 method="fir", phase="zero", fir_design="firwin", verbose=False)


def bandpass(x):
    """Zero-phase 1-9 Hz band-pass along the last axis (time)."""
    return mne.filter.filter_data(np.asarray(x, dtype=np.float64), **FILTER_KW)


def filter_envelopes(envelopes):
    """Apply the EEG band-pass to every envelope."""
    return {name: bandpass(env) for name, env in envelopes.items()}


def prepare_subject(mat_path, envelopes_filt):
    """Upsample and band-pass every trial, and attach its envelopes and labels."""
    mat = mat73.loadmat(mat_path)
    data = []
    for tr in mat["trials"]:
        eeg = tr["RawData"]["EegData"]                          # (samples, 64)
        eeg_200 = resample_poly(eeg, up=25, down=16, axis=0)   # 128 -> 200 Hz
        eeg_filt = bandpass(eeg_200.T).T

        left, right = [s[0].replace("hrtf", "dry") for s in tr["stimuli"]]
        att_file, unatt_file = (left, right) if tr["attended_ear"] == "L" else (right, left)
        n = min(len(eeg_filt), len(envelopes_filt[att_file]), len(envelopes_filt[unatt_file]))

        data.append({
            "trial_id": int(tr["TrialID"]),
            "experiment": int(tr["experiment"]),
            "story_part": int(re.search(r"part(\d)", att_file).group(1)),  # 1-4
            "condition": tr["condition"],
            "attended_ear": tr["attended_ear"],
            "repetition": bool(tr["repetition"]),
            "att_file": att_file,
            "unatt_file": unatt_file,
            "eeg": eeg_filt[:n],
            "env_att": envelopes_filt[att_file][:n],
            "env_unatt": envelopes_filt[unatt_file][:n],
        })
    return data