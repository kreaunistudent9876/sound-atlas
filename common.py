"""Paths, constants and audio helpers shared by every script."""
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import stft

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "ESC-50"
AUDIO_DIR = DATA_DIR / "audio"
THUMB_DIR = ROOT / "data" / "thumbnails"
MODEL_DIR = ROOT / "models"
FEATURE_DIR = ROOT / "features"
METADATA = ROOT / "metadata.csv"

GROUPS = ["Animals", "Nature & water", "Human (non-speech)", "Interior / domestic", "Exterior / urban"]
GROUP_COLOURS = ["#2ecc71", "#3498db", "#e74c3c", "#f1c40f", "#ecf0f1"]
REPRESENTATIONS = {
    "yamnet": "YAMNet (audio CNN)",
    "resnet18": "ResNet-18 (vision CNN on spectrogram)",
    "mfcc": "MFCC statistics (handcrafted audio)",
    "hog": "HOG (spectrogram shape only)",
}
SR = 44100


def load_audio(filename):
    y, sr = sf.read(AUDIO_DIR / filename, dtype="float32")
    assert sr == SR, f"unexpected sample rate {sr}"
    return y


def mel_filterbank(n_mels=128, n_fft=2048, sr=SR, fmin=20.0, fmax=20000.0):
    """Triangular filters spaced evenly on the mel scale."""
    to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = to_hz(np.linspace(to_mel(fmin), to_mel(fmax), n_mels + 2))
    freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)
    lo, mid, hi = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    return np.maximum(0, np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)))


_MEL = mel_filterbank()


def log_mel(y):
    """128-band log-mel spectrogram in dB on a fixed scale (-80..0), so loudness stays visible."""
    _, _, z = stft(y, fs=SR, window="hann", nperseg=2048, noverlap=2048 - 512, boundary=None, padded=False)
    z = z * 2  # hann-window STFT is normalised by the window sum; rescale so a full-scale sine is 0 dB
    power = _MEL @ (np.abs(z) ** 2)
    return np.clip(10 * np.log10(power + 1e-10), -80, 0).astype(np.float32)


def spectrogram_gray(db, size):
    """Spectrogram as a square uint8 image, low frequencies at the bottom."""
    from PIL import Image
    img = ((db[::-1] + 80) / 80 * 255).astype(np.uint8)
    return Image.fromarray(img).resize((size, size), Image.BILINEAR)
