from pathlib import Path
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt

patients = pd.read_csv("patient_splits.csv")
train = patients[patients["split"] == "train"]

fig, axes = plt.subplots(2, 1, figsize=(12, 6))

for ax, label, title in zip(axes, [1, 0], ["COPD", "Non-COPD"]):
    patient_id = train[train["label"] == label]["patient_id"].iloc[0]
    file = sorted(Path("data").rglob(f"{patient_id}_*.wav"))[0]

    sound, sample_rate = librosa.load(file, sr=None)
    seconds = len(sound) / sample_rate
    print(title, file.name, sample_rate, "Hz", round(seconds, 1), "seconds")

    librosa.display.waveshow(sound, sr=sample_rate, ax=ax)
    ax.set_title(f"{title}: {file.name}")

plt.tight_layout()
plt.show()