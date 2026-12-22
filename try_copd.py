from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from preprocess import preprocess, SAMPLE_RATE
from features import get_mfcc

WINDOW = 5 * SAMPLE_RATE
model = joblib.load("copd_model.joblib")
patients = pd.read_csv("patient_splits.csv")
copd_ids = set(patients[patients["label"] == 1]["patient_id"])

files = [f for f in sorted(Path("data").rglob("*.wav"))
         if int(f.name.split("_")[0]) in copd_ids
         and f.stem.endswith(("Meditron", "LittC2SE"))]
files = files[::max(1, len(files) // 20)]      # spread across patients

def score(file):
    sound = preprocess(file)
    rows = []
    for start in range(0, len(sound) - WINDOW + 1, WINDOW):
        mfcc = get_mfcc(sound[start:start + WINDOW])
        rows.append(np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)]))
    if not rows:
        return None
    return model.predict_proba(np.array(rows))[:, 1].mean()

hits = 0
total = 0
for file in files:
    value = score(file)
    if value is None:
        continue
    total += 1
    hits += value >= 0.5
    print(f"{file.name:40s} {value:.0%}")

print(f"\n{hits} of {total} COPD recordings scored 50% or higher")