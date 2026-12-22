"""Frozen Universal Brain Model features in half-second pieces, and a ridge
decoder that maps each piece to its 10 envelope samples."""
import pickle
import re

import mne
import numpy as np
import torch
from scipy.signal import resample_poly

from .audio import FS_TARGET
from .decoder import FS_DEC, corr

WIN_S = 8.0                               # model input window (s)
PIECE_S = 0.5                             # one time token = 100 samples at 200 Hz
PIECES_PER_WIN = int(WIN_S / PIECE_S)     # 16
ENV_PER_PIECE = int(PIECE_S * FS_DEC)     # 10 envelope samples per piece
N_CH = 64
ALPHAS_UBM = np.logspace(-2, 4, 7)        # 0.01 ... 10,000


# ---------------------------------------------------------------- model
def load_frozen(size="xtiny"):
    """Processor and frozen encoder of a released Universal Brain Model size."""
    from universal_brain import load_encoder, load_processor
    processor = load_processor(size, device="eeg")
    encoder = load_encoder(size, device="eeg", progress=False).eval()
    for p in encoder.parameters():
        p.requires_grad = False
    return processor, encoder


# ---------------------------------------------------------------- features
def trial_to_raw(trial, ch_names):
    """One trial -> MNE Raw at 200 Hz with electrode positions."""
    eeg_200 = resample_poly(trial["RawData"]["EegData"], up=25, down=16, axis=0)
    info = mne.create_info(ch_names, sfreq=FS_TARGET, ch_types="eeg")
    raw = mne.io.RawArray(eeg_200.T * 1e-6, info, verbose=False)
    raw.set_montage("standard_1005", verbose=False)
    return raw


def trial_features(trial, ch_names, processor, encoder):
    """Frozen features, (pieces, 64, D), in time order. Back-to-back 8 s
    windows; a leftover shorter than 8 s is dropped."""
    raw = trial_to_raw(trial, ch_names)
    n_win = int(raw.n_times / FS_TARGET // WIN_S)
    starts = [i * WIN_S for i in range(n_win)]
    inputs = processor(raw, starts=starts, duration=WIN_S)
    with torch.no_grad():
        tokens = encoder(**inputs)                          # (n_win, 64 * 16, D)
    D = tokens.shape[-1]
    t4 = tokens.reshape(n_win, N_CH, PIECES_PER_WIN, D)     # channel-major order
    return t4.permute(0, 2, 1, 3).reshape(n_win * PIECES_PER_WIN, N_CH, D).numpy()


def attended_files(trial):
    """(attended, unattended) dry file names of a trial."""
    left, right = [s[0].replace("hrtf", "dry") for s in trial["stimuli"]]
    return (left, right) if trial["attended_ear"] == "L" else (right, left)


def trial_envelopes(trial, envelopes_filt, n_pieces):
    """Attended and unattended envelopes at 20 Hz, each (n_pieces, 10)."""
    out = []
    for name in attended_files(trial):
        env_20 = resample_poly(envelopes_filt[name], 1, FS_TARGET // FS_DEC)
        out.append(env_20[: n_pieces * ENV_PER_PIECE].reshape(n_pieces, ENV_PER_PIECE))
    return out[0], out[1]


def build_feat_data(mat, envelopes_filt, processor, encoder, cache_file=None):
    """Features and envelopes for every trial of one subject, with labels.
    Loads cache_file if it exists, otherwise computes and saves it."""
    if cache_file is not None and cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    ch_names = [ch["Label"][0] for ch in mat["trials"][0]["FileHeader"]["Channels"]]
    feat_data = []
    for trial in mat["trials"]:
        feats = trial_features(trial, ch_names, processor, encoder).astype(np.float32)
        env_att, env_unatt = trial_envelopes(trial, envelopes_filt, len(feats))
        att_name = attended_files(trial)[0]
        feat_data.append({
            "trial_id": int(trial["TrialID"]),
            "story_part": int(re.search(r"part(\d)", att_name).group(1)),   # 1-4
            "repetition": bool(trial["repetition"]),
            "feats": feats,
            "env_att": env_att,
            "env_unatt": env_unatt,
        })
    if cache_file is not None:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "wb") as f:
            pickle.dump(feat_data, f)
    return feat_data


def eeg_pieces(feat_data, base):
    """Same pieces and envelopes, with the baseline's 1-9 Hz, 20 Hz EEG as
    features: (pieces, 64, 10). base: trial_id -> downsampled baseline trial."""
    out = []
    for d in feat_data:
        n = len(d["feats"])
        eeg = base[d["trial_id"]]["eeg"][: n * ENV_PER_PIECE]
        out.append({**d, "feats": eeg.reshape(n, ENV_PER_PIECE, N_CH).transpose(0, 2, 1)})
    return out


def flat_all(d):
    """(pieces, channels, numbers) -> (pieces, channels * numbers)."""
    return d["feats"].reshape(len(d["feats"]), -1)


# ---------------------------------------------------------------- decoder
def _dual_ridge(K, Y, alphas, D):
    """Ridge in its kernel form: one coefficient set per alpha, (rows, 10).
    Predictions are (X_new @ X_train.T) @ A. Gives the same predictions as
    ordinary ridge, with alpha scaled by trace(X'X) / D as in the baseline."""
    S, U = np.linalg.eigh(K)
    UtY = U.T @ Y
    scale = np.trace(K) / D
    return [U @ (UtY / (S + a * scale)[:, None]) for a in alphas]


def ridge_cv_pieces(data, flat_fn=flat_all, alphas=ALPHAS_UBM):
    """Leave one story part out, alpha chosen inside the training parts.
    Returns one result per test trial; rec, env_att, env_unatt are flat at
    20 Hz so evaluate.window_accuracy can score them."""
    parts = sorted({d["story_part"] for d in data})
    results = []
    for test_part in parts:
        train = [d for d in data if d["story_part"] != test_part]
        test = [d for d in data if d["story_part"] == test_part]

        # z-score with training statistics only
        X = np.concatenate([flat_fn(d) for d in train]).astype(np.float64)
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-8
        X = (X - mu) / sd
        Y = np.concatenate([d["env_att"] for d in train])
        Y = (Y - Y.mean()) / Y.std()
        D = X.shape[1]

        # row numbers of each training trial in X
        offsets = np.cumsum([0] + [len(d["feats"]) for d in train])
        rows = {d["trial_id"]: np.arange(offsets[i], offsets[i + 1]) for i, d in enumerate(train)}

        K = X @ X.T                                   # similarity of every pair of rows

        # choose alpha inside the training parts
        scores = np.zeros(len(alphas))
        for val_part in [p for p in parts if p != test_part]:
            fit = np.concatenate([rows[d["trial_id"]] for d in train if d["story_part"] != val_part])
            val = [d for d in train if d["story_part"] == val_part]
            As = _dual_ridge(K[np.ix_(fit, fit)], Y[fit], alphas, D)
            for i, A in enumerate(As):
                scores[i] += np.mean([
                    corr((K[np.ix_(rows[d["trial_id"]], fit)] @ A).ravel(), d["env_att"].ravel())
                    for d in val])
        best_alpha = alphas[np.argmax(scores)]

        # refit on all training parts, then test
        A = _dual_ridge(K, Y, [best_alpha], D)[0]
        for d in test:
            Xt = (flat_fn(d) - mu) / sd
            rec = ((Xt @ X.T) @ A).ravel()
            results.append({
                "test_part": test_part,
                "trial_id": d["trial_id"],
                "repetition": d["repetition"],
                "alpha": best_alpha,
                "r_att": corr(rec, d["env_att"].ravel()),
                "r_unatt": corr(rec, d["env_unatt"].ravel()),
                "rec": rec,
                "env_att": d["env_att"].ravel(),
                "env_unatt": d["env_unatt"].ravel(),
            })
    return results