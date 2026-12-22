import numpy as np
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

parts = [np.load(f"{s}.npz") for s in ["train", "val", "test"]]
X = np.concatenate([p["X"] for p in parts])
y = np.concatenate([p["y"] for p in parts])
devices = np.concatenate([p["devices"] for p in parts])

keep = np.isin(devices, ["Meditron", "LittC2SE"])
X, y = X[keep], y[keep]
features = np.concatenate([X.mean(axis=2), X.std(axis=2)], axis=1)

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000))
model.fit(features, y)

joblib.dump(model, "copd_model.joblib")
print("Saved model trained on", len(y), "windows")