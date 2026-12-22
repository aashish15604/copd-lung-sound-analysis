import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

def load(split):
    data = np.load(f"{split}.npz")
    X = data["X"]
    # average and spread of each MFCC over time: 40 numbers per window
    features = np.concatenate([X.mean(axis=2), X.std(axis=2)], axis=1)
    return features, data["y"], data["ids"], data["devices"]

X_train, y_train, _, devices = load("train")
X_val, y_val, ids_val, _ = load("val")

model = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000))
model.fit(X_train, y_train)

# average the window probabilities for each patient
results = pd.DataFrame({"id": ids_val, "actual": y_val,
                        "prob": model.predict_proba(X_val)[:, 1]})
per_patient = results.groupby("id").mean()
predicted = (per_patient["prob"] >= 0.5).astype(int)

print(confusion_matrix(per_patient["actual"], predicted))
print(classification_report(per_patient["actual"], predicted,
                            target_names=["Non-COPD", "COPD"]))

print("Training windows by device and class:")
print(pd.crosstab(devices, y_train))

val_devices = np.load("val.npz")["devices"]
shared = np.isin(val_devices, ["Meditron", "LittC2SE"])

sub = results[shared].groupby("id").mean()
sub_predicted = (sub["prob"] >= 0.5).astype(int)

print("\nShared devices only:")
print(confusion_matrix(sub["actual"], sub_predicted, labels=[0, 1]))
print(classification_report(sub["actual"], sub_predicted, labels=[0, 1],
                            target_names=["Non-COPD", "COPD"], zero_division=0))

keep = np.isin(devices, ["Meditron", "LittC2SE"])

model2 = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000))
model2.fit(X_train[keep], y_train[keep])

results2 = results[shared].copy()
results2["prob"] = model2.predict_proba(X_val[shared])[:, 1]
sub2 = results2.groupby("id").mean()

print("\nTrained on shared devices only:")
print(confusion_matrix(sub2["actual"], (sub2["prob"] >= 0.5).astype(int), labels=[0, 1]))