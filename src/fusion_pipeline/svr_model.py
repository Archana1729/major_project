import numpy as np
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error
import joblib
import os


def train_svr(X, y, save_path="models/svr_model.pkl"):
    """
    Train Support Vector Regression model (RBF kernel)
    on PCA-reduced multimodal features.
    """

    print("[INFO] Training SVR model...")

    svr = SVR(kernel="rbf", C=1.0, epsilon=0.01)
    svr.fit(X, y)

    y_pred = svr.predict(X)
    mae = mean_absolute_error(y, y_pred)

    print(f"[INFO] Training MAE: {mae:.4f}")

    joblib.dump(svr, save_path)
    print(f"[INFO] SVR model saved → {save_path}")

    return svr
