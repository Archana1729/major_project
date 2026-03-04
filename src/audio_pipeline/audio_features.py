import os
import librosa
import numpy as np
import pandas as pd
from src.logger import get_logger

logger = get_logger("AudioFeatures")


# -------------------------------------------------------------
# Lightweight feature extractors (FAST)
# -------------------------------------------------------------
def extract_mfcc(y, sr):
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return mfcc.mean(axis=1)


def extract_energy(y):
    return np.array([np.mean(y ** 2)])


def extract_zcr(y):
    return np.array([librosa.feature.zero_crossing_rate(y).mean()])


def extract_spectral(y, sr):
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr).mean()
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr).mean()
    return np.array([centroid, bandwidth, rolloff])


# -------------------------------------------------------------
# MAIN EXTRACTOR (super fast)
# -------------------------------------------------------------
def extract_audio_features(audio_path, covarep_path, formant_path, output_path):

    logger.info(f"FAST extract_audio_features → {audio_path}")

    # Load audio at very low speed → FAST (e.g., 8k instead of 16k)
    y, sr = librosa.load(audio_path, sr=8000)

    # ---- FAST FEATURES ----
    mfcc = extract_mfcc(y, sr)
    energy = extract_energy(y)
    zcr = extract_zcr(y)
    spectral = extract_spectral(y, sr)

    # ---- COVAREP/FORMANTS fallback (zeros) ----
    covarep = np.zeros(5)
    formants = np.zeros(5)

    # ---- Final vector ----
    final_vec = np.concatenate([
        mfcc,      # 13
        zcr,       # 1
        energy,    # 1
        spectral,  # 3
        covarep,   # 5
        formants   # 5
    ])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.save(output_path, final_vec)

    logger.info(f"Saved FAST audio vector → {output_path}")
    return final_vec


# CLI
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--id", type=str)
    args = parser.parse_args()

    pid = args.id
    audio = f"data/audio/{pid}_P/{pid}_AUDIO.wav"
    cov = f"data/audio/{pid}_P/{pid}_COVAREP.csv"
    fmt = f"data/audio/{pid}_P/{pid}_FORMANT.csv"
    out = f"data/audio_features/{pid}_audio.npy"

    extract_audio_features(audio, cov, fmt, out)
