import numpy as np
from sklearn.decomposition import PCA
import joblib
import os

def apply_pca(features, save_path="models/pca_model.pkl", n_components=100):
    """
    Automatically adjusts PCA components based on number of samples.
    """

    os.makedirs("models", exist_ok=True)

    n_samples, n_features = features.shape

    print(f"[INFO] Samples: {n_samples}, Features: {n_features}")

    # ADAPT PCA COMPONENT COUNT
    if n_samples == 1:
        # Only 1 sample → PCA cannot reduce
        n_components = 1
        print("[WARNING] Only 1 sample found → PCA forced to n_components = 1")
    else:
        # Cap PCA components to available samples
        n_components = min(n_components, n_samples)

    print(f"[INFO] Using PCA components: {n_components}")

    pca = PCA(n_components=n_components)
    reduced = pca.fit_transform(features)

    joblib.dump(pca, save_path)
    print(f"[INFO] PCA model saved → {save_path}")
    print(f"[INFO] Reduced feature size: {reduced.shape}")

    return reduced
