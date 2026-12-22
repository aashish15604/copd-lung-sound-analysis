import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

data = np.load("test.npz")
keep = np.isin(data["devices"], ["Meditron", "LittC2SE"])
X = data["X"][keep][..., np.newaxis]
y = data["y"][keep]
ids = data["ids"][keep]

scaler = np.load("scaler.npz")
X = (X - scaler["mean"]) / scaler["std"]

model = tf.keras.models.load_model("copd_cnn.keras")
prob = model.predict(X).ravel()

names = ["Non-COPD", "COPD"]

print("\nWINDOW LEVEL:", len(y), "windows")
print(confusion_matrix(y, prob >= 0.5, labels=[0, 1]))
print(classification_report(y, prob >= 0.5, labels=[0, 1],
                            target_names=names, zero_division=0))

results = pd.DataFrame({"id": ids, "actual": y, "prob": prob})
patients = results.groupby("id").mean()
actual = patients["actual"].astype(int)
predicted = (patients["prob"] >= 0.5).astype(int)

print("\nPATIENT LEVEL:", len(patients), "patients")
print(actual.value_counts().rename({0: "Non-COPD", 1: "COPD"}))
print(confusion_matrix(actual, predicted, labels=[0, 1]))
print(classification_report(actual, predicted, labels=[0, 1],
                            target_names=names, zero_division=0))