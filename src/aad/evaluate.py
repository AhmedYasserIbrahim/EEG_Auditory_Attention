"""Attention decoding accuracy on fixed-length decision windows."""
from .decoder import FS_DEC, corr


def window_accuracy(results, win_s=8, fs=FS_DEC):
    """Cut each test trial into non-overlapping windows. A window is correct
    when the reconstruction correlates more with the attended envelope.
    Returns (correct, total, per_trial) where per_trial is a list of
    (trial_id, test_part, hits, n_windows)."""
    win = int(win_s * fs)
    correct, total, per_trial = 0, 0, []
    for r in results:
        n_win = len(r["rec"]) // win          # leftover samples are dropped
        hits = 0
        for i in range(n_win):
            sl = slice(i * win, (i + 1) * win)
            hits += corr(r["rec"][sl], r["env_att"][sl]) > corr(r["rec"][sl], r["env_unatt"][sl])
        per_trial.append((r["trial_id"], r["test_part"], int(hits), n_win))
        correct += hits
        total += n_win
    return int(correct), total, per_trial