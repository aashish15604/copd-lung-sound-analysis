from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

csv_file = next(Path("data").rglob("patient_diagnosis.csv"))
patients = pd.read_csv(csv_file, names=["patient_id", "diagnosis"])

# 1 means COPD, 0 means non-COPD
patients["label"] = (patients["diagnosis"] == "COPD").astype(int)

train, rest = train_test_split(
    patients, test_size=0.30, stratify=patients["label"], random_state=42)
val, test = train_test_split(
    rest, test_size=0.50, stratify=rest["label"], random_state=42)

patients.loc[train.index, "split"] = "train"
patients.loc[val.index, "split"] = "val"
patients.loc[test.index, "split"] = "test"

patients.to_csv("patient_splits.csv", index=False)
print(pd.crosstab(patients["split"], patients["label"]))