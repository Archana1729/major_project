import os
import json
import numpy as np
from sklearn.decomposition import PCA
from sklearn.svm import SVR
import joblib
from tqdm import tqdm

LABEL_FILE = "data/labels/train_split_Depression_AVEC2017.csv"

TEXT_EMBED_DIR = "data/text_embeddings"
FEATURE_DIR    = "data/text_features"
MODEL_DIR      = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


def load_labels():
    """Load DAIC PHQ-8 labels."""
    labels = {}
    with open(LABEL_FILE, "r") as f:
        next(f)  # skip header
        for line in f:
            parts = line.strip().split(",")
            pid = parts[0]
            score = parts[2]  # PHQ8 Score
            if score != "":
                labels[pid] = float(score)
    return labels


def main():
    print("📘 Training TEXT-ONLY PCA + SVR model...")

    labels = load_labels()

    X = []
    Y = []

    # Loop through all available embeddings
    for fname in os.listdir(TEXT_EMBED_DIR):
        if not fname.endswith(".npy"):
            continue

        pid = fname.split("_")[0]  # "300_deproberta.npy" → "300"

        if pid not in labels:
            continue

        # Load embedding
        embed = np.load(os.path.join(TEXT_EMBED_DIR, fname))

        # Load PHQ + psych features
        feat_file = os.path.join(FEATURE_DIR, f"{pid}_features.json")
        if not os.path.exists(feat_file):
            continue

        with open(feat_file, "r") as f:
            d = json.load(f)

        phq = np.array(list(d["phq_features"].values()))
        psych = np.array(list(d["psychological_features"].values()))

        full_vec = np.concatenate([embed, phq, psych])

        X.append(full_vec)
        Y.append(labels[pid])

    X = np.array(X)
    Y = np.array(Y)

    print("Dataset shape:", X.shape)

    if X.shape[0] < 3:
        raise RuntimeError("❌ Need at least 3 samples to train PCA/SVR.")

    # -----------------------------
    # Train PCA
    # -----------------------------
    pca = PCA(n_components=min(50, X.shape[1]))
    X_reduced = pca.fit_transform(X)

    # -----------------------------
    # Train SVR
    # -----------------------------
    svr = SVR(kernel="rbf")
    svr.fit(X_reduced, Y)

    # Save models
    joblib.dump(pca, os.path.join(MODEL_DIR, "pca_text_only.pkl"))
    joblib.dump(svr, os.path.join(MODEL_DIR, "svr_text_only.pkl"))

    print("🎉 Training complete! Models saved:")
    print("  models/pca_text_only.pkl")
    print("  models/svr_text_only.pkl")


if __name__ == "__main__":
    main()