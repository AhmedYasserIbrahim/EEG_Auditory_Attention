"""Speech envelopes of the story audio files."""
from math import gcd
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, hilbert, resample_poly, sosfiltfilt

FS_TARGET = 200        # Hz, the rate the EEG is upsampled to
ENV_CUTOFF = 9         # Hz, low-pass on the envelope


def compute_envelope(wav_path, fs_out=FS_TARGET, cutoff=ENV_CUTOFF):
    """Loudness curve of one WAV file, low-passed and resampled to fs_out."""
    fs_audio, audio = wavfile.read(wav_path)
    audio = audio.astype(np.float64)
    if audio.ndim > 1:                       # stereo -> mono
        audio = audio.mean(axis=1)
    env = np.abs(hilbert(audio))             # loudness at each moment
    sos = butter(4, cutoff, btype="low", fs=fs_audio, output="sos")
    env = sosfiltfilt(sos, env)              # keep changes below the cutoff
    g = gcd(int(fs_out), int(fs_audio))
    return resample_poly(env, fs_out // g, fs_audio // g)


def load_envelopes(stim_dir):
    """Envelope of every dry story file, keyed by file name."""
    return {wav.name: compute_envelope(wav)
            for wav in sorted(Path(stim_dir).glob("*_dry.wav"))}