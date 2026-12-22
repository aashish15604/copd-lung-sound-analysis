import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.metrics import classification_report, confusion_matrix

def build_model():
    return tf.keras.Sequential([
        layers.Input((20, 157, 1)),
        layers.Conv2D(16, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.Conv2D(32, 3, padding="same", activation="relu"),
        layers.MaxPooling2D(2),
        layers.AveragePooling2D((1, 39)),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(1, activation="sigmoid"),
    ])

parts = [np.load(f"{s}.npz") for s in ["train", "val", "test"]]
X = np.concatenate([p["X"] for p in parts])
y = np.concatenate([p["y"] for p in parts])
ids = np.concatenate([p["ids"] for p in parts])
devices = np.concatenate([p["devices"] for p in parts])

keep = np.isin(devices, ["Meditron", "LittC2SE"])
X, y, ids = X[keep][..., np.newaxis], y[keep], ids[keep]

folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
all_results = []

for number, (train_idx, test_idx) in enumerate(folds.split(X, y, groups=ids), 1):
    tf.keras.utils.set_random_seed(42)

    # hold out some training PATIENTS to decide when to stop training
    inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    a, b = next(inner.split(train_idx, groups=ids[train_idx]))
    fit_idx, stop_idx = train_idx[a], train_idx[b]

    mean = X[fit_idx].mean(axis=(0, 2, 3), keepdims=True)
    std = X[fit_idx].std(axis=(0, 2, 3), keepdims=True)
    norm = lambda data: (data - mean) / std

    weights = {0: len(fit_idx) / (2 * np.sum(y[fit_idx] == 0)),
               1: len(fit_idx) / (2 * np.sum(y[fit_idx] == 1))}

    model = build_model()
    model.compile(optimizer="adam", loss="binary_crossentropy")
    model.fit(norm(X[fit_idx]), y[fit_idx],
              validation_data=(norm(X[stop_idx]), y[stop_idx]),
              epochs=40, batch_size=32, class_weight=weights, verbose=0,
              callbacks=[tf.keras.callbacks.EarlyStopping(
                  patience=6, restore_best_weights=True)])

    fold = pd.DataFrame({"id": ids[test_idx], "actual": y[test_idx],
                         "prob": model.predict(norm(X[test_idx]), verbose=0).ravel()})
    all_results.append(fold.groupby("id").mean())
    print("Fold", number, "done")

patients = pd.concat(all_results)
actual = patients["actual"].astype(int)
predicted = (patients["prob"] >= 0.5).astype(int)

print("Patients:", len(patients))
print(confusion_matrix(actual, predicted, labels=[0, 1]))
print(classification_report(actual, predicted, labels=[0, 1],
                            target_names=["Non-COPD", "COPD"]))
from sklearn.metrics import roc_auc_score
print("AUC:", round(roc_auc_score(actual, patients["prob"]), 3))