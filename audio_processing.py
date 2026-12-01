"""
audio_processing.py
-------------------
The ONE preprocessing pipeline for SoundSense AI.

The same functions are used in:
  * the training notebook (train / validation / test features)
  * the Streamlit app (uploaded or recorded audio)

Keeping a single implementation guarantees there is no "training/inference
mismatch" - a classic cause of a model that scores well in the notebook but
fails in the real application.

Pipeline (see waveform_to_logmel):
  1. load      -> mono, resampled to 22,050 Hz
  2. fix length-> exactly 5 s (zero-pad or trim)
  3. normalize -> peak amplitude scaled to 1.0
  4. Mel spectrogram (128 bands, power spectrum)
  5. convert power -> decibels (log scale)
  6. standardize with mean/std computed on the TRAINING set only
"""

import numpy as np
import librosa
import soundfile as sf

# ----------------------------- constants -----------------------------------
SAMPLE_RATE = 22050                          # Hz, all audio is resampled to this
DURATION = 5.0                               # seconds, every clip is made this long
N_SAMPLES = int(SAMPLE_RATE * DURATION)      # 110,250 samples
N_MELS = 128                                 # Mel frequency bands (image height)
N_FFT = 2048                                 # FFT window (about 93 ms)
HOP_LENGTH = 512                             # step between windows (about 23 ms)
TOP_DB = 80                                  # dynamic range kept after dB conversion
N_FRAMES = 1 + N_SAMPLES // HOP_LENGTH       # 216 time frames (image width)
INPUT_SHAPE = (N_MELS, N_FRAMES, 1)          # (height, width, channels) for the CNN


# ESC-50 metadata uses names like "crackling_fire"; these are the names shown to people.
DISPLAY_NAMES = {
    "dog": "Dog",
    "rain": "Rain",
    "sea_waves": "Sea waves",
    "crying_baby": "Crying baby",
    "clock_tick": "Clock tick",
    "sneezing": "Sneezing",
    "helicopter": "Helicopter",
    "chainsaw": "Chainsaw",
    "rooster": "Rooster",
    "crackling_fire": "Fire crackling",
}


def display_name(category):
    """Human-friendly class name, e.g. 'crackling_fire' -> 'Fire crackling'."""
    return DISPLAY_NAMES.get(category, category.replace("_", " ").capitalize())


class AudioLoadError(Exception):
    """Raised when a file cannot be decoded as audio."""


# ----------------------------- step 1: load --------------------------------
def load_audio(path):
    """Load an audio file as a mono float32 signal at SAMPLE_RATE.

    Why: files come in many formats / sample rates / channel counts. The CNN
    expects one consistent representation.
    """
    try:
        y, _ = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    except Exception as exc:  # decoder errors differ between formats
        raise AudioLoadError(
            "Could not read this file as audio. Upload a valid WAV or MP3 file."
        ) from exc
    if y.size == 0:
        raise AudioLoadError("The audio file is empty.")
    return y.astype(np.float32)


def audio_info(path):
    """Return (original_sample_rate, original_duration_seconds) of a file."""
    try:
        info = sf.info(path)
        return info.samplerate, info.duration
    except Exception:
        sr = librosa.get_samplerate(path)
        return sr, librosa.get_duration(path=path)


# ----------------------------- step 2: fixed length ------------------------
def fix_length(y, n_samples=N_SAMPLES):
    """Zero-pad or trim to exactly n_samples.

    Why: a CNN needs the same input size every time. ESC-50 clips are already
    5 s, but user uploads can be any length.
    """
    if len(y) >= n_samples:
        return y[:n_samples]
    return np.pad(y, (0, n_samples - len(y)))


# ----------------------------- step 3: amplitude ---------------------------
def normalize_amplitude(y):
    """Peak-normalize so the loudest sample has magnitude 1.0.

    Why: recordings have very different volumes; the class should not depend
    on how loud the microphone gain was. Silent clips are returned unchanged.
    """
    peak = np.max(np.abs(y))
    if peak < 1e-8:
        return y
    return (y / peak).astype(np.float32)


# ----------------------------- steps 4-5: log-Mel --------------------------
def waveform_to_logmel(y):
    """Waveform -> log-Mel spectrogram of shape (N_MELS, N_FRAMES), in dB.

    * Mel scale: spaces frequencies like human hearing (finer at low pitch).
    * Power -> dB: sound energy spans a huge range; the log scale compresses
      it so quiet and loud details are both visible to the CNN.
    """
    y = normalize_amplitude(fix_length(y))
    mel = librosa.feature.melspectrogram(
        y=y, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=1.0, top_db=TOP_DB)
    return log_mel.astype(np.float32)


def file_to_logmel(path):
    """Convenience: audio file -> log-Mel spectrogram."""
    return waveform_to_logmel(load_audio(path))


# ----------------------------- step 6: standardize -------------------------
def standardize(log_mel, mean, std):
    """Scale features with TRAINING-set statistics and add a channel axis.

    Works on one spectrogram (H, W) -> (H, W, 1) or a batch (N, H, W) -> (N, H, W, 1).
    """
    x = (log_mel - mean) / (std + 1e-8)
    return x[..., np.newaxis].astype(np.float32)


# ----------------------------- long audio ----------------------------------
def split_into_windows(y, hop_seconds=2.5):
    """Cut a long signal into 5-second windows (for the timeline view).

    Returns a list of (start_time_seconds, window_waveform).
    """
    hop = int(hop_seconds * SAMPLE_RATE)
    if len(y) <= N_SAMPLES:
        return [(0.0, fix_length(y))]
    windows = []
    for start in range(0, len(y) - N_SAMPLES + 1, hop):
        windows.append((start / SAMPLE_RATE, y[start:start + N_SAMPLES]))
    # make sure the tail of the recording is covered
    if (len(y) - N_SAMPLES) % hop != 0:
        windows.append(((len(y) - N_SAMPLES) / SAMPLE_RATE, y[-N_SAMPLES:]))
    return windows
