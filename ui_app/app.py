import sys
import os
import streamlit as st
import numpy as np
import json
import soundfile as sf
import subprocess
import matplotlib.pyplot as plt

# -----------------------------
# Fix module import path
# -----------------------------
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)

# -----------------------------
# Pipeline imports
# -----------------------------
from src.audio_pipeline.whisper_asr import transcribe_file
from src.text_pipeline.summarize_llm import generate_summary
from src.text_pipeline.question_features import extract_question_features
from src.text_pipeline.deproberta_features import extract_deproberta_embedding
from src.fusion_pipeline.predict import final_prediction_text_only


# -----------------------------
# Convert audio to Whisper-safe format
# -----------------------------
def convert_audio(path):
    out = path.replace(".wav", "_clean.wav")
    cmd = ["ffmpeg", "-y", "-i", path, "-ac", "1", "-ar", "16000", out]
    subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return out


# -----------------------------
# Streamlit UI setup
# -----------------------------
st.set_page_config(page_title="Depression Screening", layout="wide")
st.title("🧠 Clinical Depression Screening — Text + Audio")

UPLOAD_DIR = "data/uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

audio_file = st.file_uploader("🎤 Upload WAV Audio", type=["wav"])

# -----------------------------
# Main pipeline
# -----------------------------
if audio_file:

    # Save uploaded audio
    audio_path = os.path.join(UPLOAD_DIR, audio_file.name)
    with open(audio_path, "wb") as f:
        f.write(audio_file.read())
    st.success("Audio uploaded successfully.")

    # Validate audio duration
    data, sr = sf.read(audio_path)
    if len(data) < sr:
        st.error("Audio too short (must be at least 1 second).")
        st.stop()

    # Convert audio for Whisper
    clean_audio = convert_audio(audio_path)

    # -----------------------------
    # STEP 1 — Whisper transcription
    # -----------------------------
    st.subheader("Step 1 — Whisper Speech-to-Text")

    transcript_path = clean_audio.replace(".wav", ".txt").replace("uploads", "whisper_transcripts")
    text = transcribe_file(clean_audio, transcript_path)

    if not text:
        st.error("❌ Whisper failed to produce text.")
        st.stop()

    st.text(text[:300] + " ...")

    # -----------------------------
    # STEP 2 — Summary
    # -----------------------------
    st.subheader("Step 2 — Summary (Offline T5)")

    summary_path = transcript_path.replace(".txt", "_summary.txt").replace("whisper_transcripts", "cleaned_transcripts")
    summary = generate_summary(transcript_path, summary_path)
    st.text(summary[:300] + " ...")

    # -----------------------------
    # STEP 3 — PHQ Features
    # -----------------------------
    st.subheader("Step 3 — PHQ Feature Extraction")

    feat_path = summary_path.replace("_summary", "_features").replace("cleaned_transcripts", "text_features")
    extract_question_features(summary_path, feat_path)

    with open(feat_path) as f:
        feats = json.load(f)
    st.json(feats)

    # -----------------------------
    # STEP 4 — Text Embedding
    # -----------------------------
    st.subheader("Step 4 — Text Embedding")

    # Build normalized embedding filename
    base = os.path.basename(summary_path).replace("_summary.txt", "")
    embed_filename = base + "_deproberta.npy"
    embed_path = os.path.join("data/text_embeddings", embed_filename)

    with st.spinner("Encoding text..."):
        extract_deproberta_embedding(summary_path, embed_path)

    st.success("Text embedding saved → " + embed_filename)

    # -----------------------------
    # STEP 5 — Prediction
    # -----------------------------
    st.subheader("Step 5 — Depression Severity Score")

    score = final_prediction_text_only(feat_path, embed_path)
    st.success(f"🧠 Depression Score: **{score:.2f} / 100**")

    # -----------------------------
    # RADAR VISUALIZATION
    # -----------------------------
    st.subheader("📊 Psychological Radar Chart")

    labels = list(feats["psychological_features"].keys())
    values = list(feats["psychological_features"].values())
    values.append(values[0])  # close radar loop

    angles = np.linspace(0, 2 * np.pi, len(values))

    fig = plt.figure(figsize=(6, 6))
    ax = plt.subplot(111, polar=True)
    ax.plot(angles, values)
    ax.fill(angles, values, alpha=0.3)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels)

    st.pyplot(fig)

# Final message
st.info("Upload a WAV file above to begin screening.")
