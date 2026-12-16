"""Shared helpers. Used by BOTH the training notebook and app.py,
so the signal is preprocessed in exactly the same way for training and prediction."""
import warnings
from fractions import Fraction

import mne
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import resample_poly, welch

CHANNEL = "EEG Fpz-Cz"          # the EEG channel we use
SFREQ = 100                     # Sleep-EDF is recorded at 100 Hz
EPOCH_SEC = 30                  # sleep is scored in 30-second windows
EPOCH_LEN = SFREQ * EPOCH_SEC   # 3000 samples per window

N_BINS = 60        # frequency bins: 0.5 Hz ... 30 Hz in 0.5 Hz steps
N_CONTEXT = 5      # each sample = the window itself + 2 windows before + 2 after

STAGES = ["Wake", "N1", "N2", "N3", "REM"]

# Names used in the Sleep-EDF hypnogram files -> our class numbers.
# Stages 3 and 4 are merged into N3 (modern standard).
LABEL_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
}


def _spectra(windows):
    """30 s windows (n, 3000) -> log power spectrum (n, 60), standardised within the night."""
    _, power = welch(windows, fs=SFREQ, nperseg=2 * SFREQ, axis=-1)     # 0 ... 50 Hz, 0.5 Hz steps
    log_power = np.log10(power[:, 1:N_BINS + 1] + 1e-12)                # keep 0.5 ... 30 Hz
    # standardise each frequency over the night -> removes person-to-person scale differences
    return (log_power - log_power.mean(axis=0)) / (log_power.std(axis=0) + 1e-6)


def _add_context(spec):
    """(n, 60) -> (n, 60, 5): every window gets its neighbours as extra channels."""
    pad = N_CONTEXT // 2
    padded = np.concatenate([np.repeat(spec[:1], pad, axis=0), spec, np.repeat(spec[-1:], pad, axis=0)])
    return np.stack([padded[i : i + len(spec)] for i in range(N_CONTEXT)], axis=-1).astype("float32")


def _normalise(signal):
    """Whole recording: mean 0, std 1 (keeps relative wave sizes inside a night)."""
    signal = (signal - signal.mean()) / (signal.std() + 1e-12)
    return np.clip(signal, -10, 10).astype("float32")


def _to_model_input(signal):
    """Normalised 100 Hz signal -> (n_windows, 60, 5) model input."""
    n = len(signal) // EPOCH_LEN
    windows = signal[: n * EPOCH_LEN].reshape(n, EPOCH_LEN)
    return _add_context(_spectra(windows))


def edf_channels(psg_path):
    """Names of all channels inside an EDF file (so the user can pick the EEG one)."""
    return list(mne.io.read_raw_edf(psg_path, preload=False, verbose="error").ch_names)


def signal_from_array(values, sfreq):
    """Plain list of EEG numbers (e.g. from a CSV) recorded at `sfreq` Hz -> model input."""
    values = np.nan_to_num(np.asarray(values, dtype="float64"))
    if abs(sfreq - SFREQ) > 1e-6:
        ratio = Fraction(SFREQ / sfreq).limit_denominator(1000)
        values = resample_poly(values, ratio.numerator, ratio.denominator)
    x = _to_model_input(_normalise(values))
    if len(x) < 5:
        raise ValueError("The recording is too short: at least 2.5 minutes of EEG are needed.")
    return x


def load_night(psg_path, hyp_path=None, trim=False, channel=CHANNEL):
    """Read one night of sleep.

    Returns (x, y):
      x -> array (n_windows, 60, 5): log power spectrum of each 30 s window,
           plus its 2 neighbours before and after (context)
      y -> stage number per window (0-4), or None if no hypnogram is given
    trim=True removes the very long Wake periods at the start/end of the
    recording (keeps 30 min before and after sleep) - used for training only.
    """
    raw = mne.io.read_raw_edf(psg_path, include=[channel], preload=True, verbose="error")
    if int(round(raw.info["sfreq"])) != SFREQ:
        raw.resample(SFREQ)

    signal = _normalise(raw.get_data()[0])

    # No labels (user upload without hypnogram): just cut into 30 s windows
    if hyp_path is None:
        return _to_model_input(signal), None

    # With labels: each annotation is cut into 30 s windows
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw.set_annotations(mne.read_annotations(hyp_path))
        events, _ = mne.events_from_annotations(
            raw, event_id=LABEL_MAP, chunk_duration=EPOCH_SEC, verbose="error"
        )

    xs, ys = [], []
    for sample, _, label in events:
        start = int(sample - raw.first_samp)
        if start >= 0 and start + EPOCH_LEN <= len(signal):
            xs.append(signal[start : start + EPOCH_LEN])
            ys.append(label)
    if not xs:
        return np.zeros((0, N_BINS, N_CONTEXT), "float32"), np.zeros((0,), "int64")
    x = _add_context(_spectra(np.array(xs, dtype="float32")))
    y = np.array(ys, dtype="int64")

    if trim and (y != 0).any():
        asleep = np.where(y != 0)[0]
        lo = max(0, asleep[0] - 60)             # 60 windows = 30 minutes
        hi = min(len(y), asleep[-1] + 61)
        x, y = x[lo:hi], y[lo:hi]
    return x, y


def smooth_probs(probs, size=5):
    """Average each window's stage probabilities with its neighbours (size 5 = 2.5 minutes).
    Real sleep stages last for minutes, so one-window flickers are usually mistakes."""
    return uniform_filter1d(np.asarray(probs, dtype="float64"), size=size, axis=0, mode="nearest")
