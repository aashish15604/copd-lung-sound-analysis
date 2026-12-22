from pathlib import Path
import pandas as pd

patients = pd.read_csv("patient_splits.csv")
wav_files = sorted(Path("data").rglob("*.wav"))

for label, name in [(1, "COPD"), (0, "Non-COPD")]:
    ids = set(patients[patients["label"] == label]["patient_id"])
    found = [f.name for f in wav_files
             if int(f.name.split("_")[0]) in ids
             and f.stem.endswith(("Meditron", "LittC2SE"))]
    print(name, found[:3])