import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

parts = [np.load(f"{s}.npz") for s in ["train", "val", "test"]]
X = np.concatenate([p["X"] for p in parts])
y = np.concatenate([p["y"] for p in parts])
ids = np.concatenate([p["ids"] for p in parts])
devices = np.concatenate([p["devices"] for p in parts])

keep = np.isin(devices, ["Meditron", "LittC2SE"])
X, y, ids = X[keep], y[keep], ids[keep]
features = np.concatenate([X.mean(axis=2), X.std(axis=2)], axis=1)

folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
all_results = []

for train_idx, test_idx in folds.split(features, y, groups=ids):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000))
    model.fit(features[train_idx], y[train_idx])

    fold = pd.DataFrame({"id": ids[test_idx], "actual": y[test_idx],
                         "prob": model.predict_proba(features[test_idx])[:, 1]})
    all_results.append(fold.groupby("id").mean())

patients = pd.concat(all_results)
actual = patients["actual"].astype(int)
predicted = (patients["prob"] >= 0.5).astype(int)

print("Patients:", len(patients))
print(confusion_matrix(actual, predicted, labels=[0, 1]))
print(classification_report(actual, predicted, labels=[0, 1],
                            target_names=["Non-COPD", "COPD"]))
from sklearn.metrics import roc_auc_score
print("AUC:", round(roc_auc_score(actual, patients["prob"]), 3))