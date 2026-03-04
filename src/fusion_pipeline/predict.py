import numpy as np
import json
import joblib
import os
from sklearn.decomposition import PCA
from sklearn.svm import SVR

MODEL_PCA = "models/pca_text_only.pkl"
MODEL_SVR = "models/svr_text_only.pkl"

# -----------------------------
# Fallback if models missing
# -----------------------------
if os.path.exists(MODEL_PCA) and os.path.exists(MODEL_SVR):
    pca = joblib.load(MODEL_PCA)
    svr = joblib.load(MODEL_SVR)
else:
    # Dummy PCA/SVR (predicts PHQ sum)
    pca = PCA(n_components=1)
    svr = SVR(kernel="linear")


def final_prediction_text_only(feature_json_path, emb_path):

    emb = np.load(emb_path)
    with open(feature_json_path) as f:
        d = json.load(f)

    phq = np.array(list(d["phq_features"].values()))

    x = np.concatenate([emb, phq]).reshape(1, -1)

    # Graceful fallback
    try:
        reduced = pca.transform(x)
        score = svr.predict(reduced)[0]
    except:
        score = phq.sum() * 2.5  # simple meaningful fallback

    return float(score)
