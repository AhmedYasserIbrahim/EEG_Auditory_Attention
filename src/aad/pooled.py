"""Linear backward decoder trained on all subjects together.
Leave one story part out: the same part is held out for every subject,
because all subjects heard the same stories."""
import numpy as np

from .decoder import ALPHAS, LAGS, corr, lag_matrix

N_CH = 64
D = N_CH * len(LAGS)                         # 384 inputs, as in the baseline


def _design(d, mu, sd):
    """Lag matrix of one trial, z-scored with its own subject's statistics."""
    return lag_matrix((d["eeg"] - mu) / sd)


def cross_validate_pooled(all_data, alphas=ALPHAS):
    """all_data: subject -> list of trials from decoder.downsample.
    Returns subject -> results, with the same keys as decoder.cross_validate,
    so evaluate.window_accuracy can score each subject."""
    parts = sorted({d["story_part"] for trials in all_data.values() for d in trials})
    results = {s: [] for s in all_data}

    for test_part in parts:
        train_parts = [p for p in parts if p != test_part]

        # 1. z-score statistics from training trials only, one set per subject
        stats = {}
        for s, trials in all_data.items():
            eeg = np.concatenate([d["eeg"] for d in trials if d["story_part"] in train_parts])
            stats[s] = (eeg.mean(axis=0), eeg.std(axis=0))
        env = np.concatenate([d["env_att"] for trials in all_data.values()
                              for d in trials if d["story_part"] in train_parts])
        env_mu, env_sd = env.mean(), env.std()

        # 2. Sum X'X and X'y over all subjects, kept separately per story part
        R = {p: np.zeros((D, D)) for p in train_parts}
        r = {p: np.zeros(D) for p in train_parts}
        for s, trials in all_data.items():
            for d in trials:
                if d["story_part"] == test_part:
                    continue
                X = _design(d, *stats[s])
                y = (d["env_att"] - env_mu) / env_sd
                R[d["story_part"]] += X.T @ X
                r[d["story_part"]] += X.T @ y

        def solve(use_parts, alpha_list):
            """Ridge weights (D, len(alpha_list)) from the summed parts."""
            Rs = sum(R[p] for p in use_parts)
            rs = sum(r[p] for p in use_parts)
            scale = np.trace(Rs) / D             # same alpha scaling as fit_ridge
            return np.stack([np.linalg.solve(Rs + a * scale * np.eye(D), rs)
                             for a in alpha_list], axis=1)

        # 3. Choose alpha inside the training parts
        scores = np.zeros(len(alphas))
        for val_part in train_parts:
            W = solve([p for p in train_parts if p != val_part], alphas)
            val_r = []
            for s, trials in all_data.items():
                for d in trials:
                    if d["story_part"] == val_part:
                        P = _design(d, *stats[s]) @ W          # (samples, alphas)
                        val_r.append([corr(P[:, i], d["env_att"]) for i in range(len(alphas))])
            scores += np.mean(val_r, axis=0)
        best_alpha = alphas[np.argmax(scores)]

        # 4. Refit on all training parts, then test every subject on the held-out part
        w = solve(train_parts, [best_alpha])[:, 0]
        for s, trials in all_data.items():
            for d in trials:
                if d["story_part"] != test_part:
                    continue
                rec = _design(d, *stats[s]) @ w
                results[s].append({
                    "test_part": test_part,
                    "trial_id": d["trial_id"],
                    "repetition": d["repetition"],
                    "alpha": best_alpha,
                    "r_att": corr(rec, d["env_att"]),
                    "r_unatt": corr(rec, d["env_unatt"]),
                    "rec": rec, "env_att": d["env_att"], "env_unatt": d["env_unatt"],
                })
        print(f"Held-out part {test_part}: alpha = {best_alpha:g}")
    return results