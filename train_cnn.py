import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers
from sklearn.metrics import confusion_matrix

tf.keras.utils.set_random_seed(42)

def load(split):
    data = np.load(f"{split}.npz")
    keep = np.isin(data["devices"], ["Meditron", "LittC2SE"])
    X = data["X"][keep][..., np.newaxis]   # add a "channel", like a grey image
    return X, data["y"][keep], data["ids"][keep]

X_train, y_train, _ = load("train")
X_val, y_val, ids_val = load("val")

# scale each MFCC row using TRAINING data only
mean = X_train.mean(axis=(0, 2, 3), keepdims=True)
std = X_train.std(axis=(0, 2, 3), keepdims=True)
X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
np.savez("scaler.npz", mean=mean, std=std)

model = tf.keras.Sequential([
    layers.Input((20, 157, 1)),
    layers.Conv2D(16, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.Conv2D(32, 3, padding="same", activation="relu"),
    layers.MaxPooling2D(2),
    layers.AveragePooling2D((1, 39)),      # average over time
    layers.Flatten(),
    layers.Dropout(0.3),
    layers.Dense(1, activation="sigmoid"), # probability of COPD
])
model.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

total = len(y_train)
weights = {0: total / (2 * np.sum(y_train == 0)),
           1: total / (2 * np.sum(y_train == 1))}

stop = tf.keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)
history = model.fit(X_train, y_train, validation_data=(X_val, y_val),
                    epochs=50, batch_size=32, class_weight=weights,
                    callbacks=[stop])
model.save("copd_cnn.keras")

results = pd.DataFrame({"id": ids_val, "actual": y_val,
                        "prob": model.predict(X_val).ravel()})
p = results.groupby("id").mean()
print(confusion_matrix(p["actual"], (p["prob"] >= 0.5).astype(int), labels=[0, 1]))

plt.plot(history.history["loss"], label="train")
plt.plot(history.history["val_loss"], label="validation")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.savefig("loss.png")
plt.show()