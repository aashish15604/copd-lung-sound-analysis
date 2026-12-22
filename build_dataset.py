from pathlib import Path
import numpy as np
import pandas as pd
from preprocess import preprocess, SAMPLE_RATE
from features import get_mfcc

WINDOW = 5 * SAMPLE_RATE   # 5 seconds

patients = pd.read_csv("patient_splits.csv")
files = sorted(Path("data").rglob("*.wav"))

for split in ["train", "val", "test"]:
    X, y, ids, devices = [], [], [], []

    for _, patient in patients[patients["split"] == split].iterrows():
        patient_id = patient["patient_id"]

        for file in files:
            if int(file.name.split("_")[0]) != patient_id:
                continue

            sound = preprocess(file)

            for start in range(0, len(sound) - WINDOW + 1, WINDOW):
                X.append(get_mfcc(sound[start:start + WINDOW]))
                y.append(patient["label"])
                ids.append(patient_id)
                devices.append(file.stem.split("_")[-1])

    np.savez(f"{split}.npz", X=np.array(X), y=np.array(y),
             ids=np.array(ids), devices=np.array(devices))
    print(split, np.array(X).shape, "COPD:", sum(y), "Non-COPD:", len(y) - sum(y))