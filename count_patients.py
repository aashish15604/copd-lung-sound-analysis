from pathlib import Path
import pandas as pd

data = Path("data")
audio_files = list(data.rglob("*.wav"))
csv_file = next(data.rglob("patient_diagnosis.csv"))

patients = pd.read_csv(csv_file, names=["patient_id", "diagnosis"])

ids = [int(f.name.split("_")[0]) for f in audio_files]
recordings = pd.DataFrame({"patient_id": ids})
recordings = recordings.merge(patients, on="patient_id")

print("Audio files:", len(audio_files))
print("\nPatients per class:")
print(patients["diagnosis"].value_counts())
print("\nRecordings per class:")
print(recordings["diagnosis"].value_counts())