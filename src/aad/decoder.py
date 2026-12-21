"""Linear backward decoder with leave-one-story-part-out cross-validation."""
import numpy as np
from scipy.signal import resample_poly

FS_DEC = 20                                   # decoder sampling rate (Hz)
LAG_MS = 250                                  # longest EEG delay used
LAGS = np.arange(0, int(LAG_MS / 1000 * FS_DEC) + 1)   # 0..5 samples
ALPHAS = np.logspace(-3, 3, 7)                # ridge strengths to try
SIGNALS = ("eeg", "env_att", "env_unatt")


def downsample(data, fs_in=200, fs_out=FS_DEC):
    """Downsample EEG and envelopes of every trial (content is below 9 Hz)."""
    down = fs_in // fs_out
    return [{**{k: v for k, v in d.items() if k not in SIGNALS},
             **{k: resample_poly(d[k], 1, down, axis=0) for k in SIGNALS}}
            for d in data]


def lag_matrix(eeg, lags=LAGS):
    """Row t holds EEG at t + lag for every channel and lag.
    Shape (samples, channels * lags). Rows past the end are zero."""
    T, C = eeg.shape
    X = np.zeros((T, C * len(lags)))
    for i, k in enumerate(lags):
        X[: T - k, i * C:(i + 1) * C] = eeg[k:]
    return X


def fit_ridge(X, y, alpha):
    """Ridge regression. alpha is scaled by the average feature variance."""
    R = X.T @ X
    lam = alpha * np.trace(R) / R.shape[0]
    return np.linalg.solve(R + lam * np.eye(R.shape[0]), X.T @ y)


def corr(a, b):
    return np.corrcoef(a, b)[0, 1]


def cross_validate(ds, alphas=ALPHAS):
    """Leave one story part out. Returns one result per test trial,
    including the reconstruction so windows can be scored later."""
    parts = sorted({d["story_part"] for d in ds})
    results = []
    for test_part in parts:
        train = [d for d in ds if d["story_part"] != test_part]
        test = [d for d in ds if d["story_part"] == test_part]

        # z-score with statistics from the training trials only
        train_eeg = np.concatenate([d["eeg"] for d in train])
        mu, sd = train_eeg.mean(axis=0), train_eeg.std(axis=0)
        env_all = np.concatenate([d["env_att"] for d in train])
        env_mu, env_sd = env_all.mean(), env_all.std()
        X = {d["trial_id"]: lag_matrix((d["eeg"] - mu) / sd) for d in ds}
        y = {d["trial_id"]: (d["env_att"] - env_mu) / env_sd for d in ds}

        # choose alpha inside the training set
        inner_scores = np.zeros(len(alphas))
        for val_part in [p for p in parts if p != test_part]:
            fit_tr = [d for d in train if d["story_part"] != val_part]
            val = [d for d in train if d["story_part"] == val_part]
            Xtr = np.concatenate([X[d["trial_id"]] for d in fit_tr])
            ytr = np.concatenate([y[d["trial_id"]] for d in fit_tr])
            for a_i, alpha in enumerate(alphas):
                w = fit_ridge(Xtr, ytr, alpha)
                inner_scores[a_i] += np.mean(
                    [corr(X[d["trial_id"]] @ w, y[d["trial_id"]]) for d in val])
        best_alpha = alphas[np.argmax(inner_scores)]

        # refit on all training trials and test
        Xtr = np.concatenate([X[d["trial_id"]] for d in train])
        ytr = np.concatenate([y[d["trial_id"]] for d in train])
        w = fit_ridge(Xtr, ytr, best_alpha)
        for d in test:
            rec = X[d["trial_id"]] @ w
            results.append({
                "test_part": test_part,
                "trial_id": d["trial_id"],
                "repetition": d["repetition"],
                "alpha": best_alpha,
                "r_att": corr(rec, d["env_att"]),
                "r_unatt": corr(rec, d["env_unatt"]),
                "rec": rec, "env_att": d["env_att"], "env_unatt": d["env_unatt"],
            })
    return results