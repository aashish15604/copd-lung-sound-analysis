# COPD vs Non-COPD from Lung Sounds (Experimental)
**Live demo:**https://copd-lung-sound.streamlit.app/

A Python pipeline and Streamlit app that compares a lung sound recording with patterns learned from a public dataset, to explore whether respiratory audio carries a signal for COPD.

> **Research prototype, not a medical device.** It cannot diagnose COPD, detect exacerbations or estimate severity. Any health concern needs a qualified doctor.

## Summary

- **Task:** classify a patient as COPD or non-COPD from stethoscope recordings (ICBHI 2017 dataset).
- **Pipeline:** resample, band-pass filter, normalise, cut into 5-second windows, extract MFCCs, classify, average window scores per patient.
- **Models:** logistic regression on MFCC statistics, and a small CNN on MFCC images.
- **Honest result:** with proper patient-level evaluation the signal is **weak**. Logistic regression reaches AUC 0.78 and finds about half of the COPD patients. The CNN did not beat it.
- **Main lessons:** split by patient, check for recording-device bias, keep a test set untouched, and report weak results as they are.

## App preview

| COPD recording, scored COPD-like (hit) | COPD recording, scored non-COPD-like (miss) | Non-COPD recording, scored non-COPD-like |
|---|---|---|
| ![hit](screenshots/result-copd-hit.png) | ![miss](screenshots/result-copd-miss.png) | ![non-COPD](screenshots/result-non-copd.png) |

All three recordings come from the training data. The miss is shown on purpose: in cross-validation the model finds only about half of COPD patients.

## Background and scope

This is an independent Python rebuild of the idea behind a college project, "COPD Exacerbation Detection Using Deep Learning" (MATLAB, EMD + DWT + MFCC + hybrid neural network). No original code was used. The public dataset has **no exacerbation or severity labels**, so this project does **COPD vs non-COPD** only. EMD and DWT from the original were not implemented here, and no accuracy figures from the original are reused.

## Dataset

[ICBHI 2017 Respiratory Sound Database](https://bhichallenge.med.auth.gr/) (also on Kaggle as "Respiratory Sound Database"): 920 recordings from 126 patients.

| Group | Patients | Recordings |
|---|---|---|
| COPD | 64 | 793 |
| Non-COPD (healthy, URTI, pneumonia, bronchiectasis, bronchiolitis, LRTI, asthma) | 62 | 127 |

Recordings are heavily imbalanced (always guessing "COPD" gives about 86% recording-level accuracy), so accuracy alone is misleading.

Citation: Rocha et al., "An open access database for the evaluation of respiratory sound classification algorithms", Physiological Measurement, 2019.

## Method

**Preprocessing (`preprocess.py`):** resample to 4 kHz, band-pass 100 to 1800 Hz (4th-order Butterworth, zero-phase), scale peak to 1.

**Windows and features (`build_dataset.py`, `features.py`):** non-overlapping 5-second windows, 20 MFCCs (`n_fft=512`, `hop_length=128`, 40 mel bands, 100 to 1800 Hz). For logistic regression, the mean and standard deviation of each MFCC over time (40 numbers per window). For the CNN, the full 20 x 157 MFCC image.

**Patient-level evaluation:** all windows of a patient stay in the same split. Window scores are averaged to one score per patient (threshold 0.5).

**Models:** logistic regression (`class_weight="balanced"`), and a small CNN (two Conv2D layers, pooling over time, dropout, early stopping on held-out training patients).

## Finding: recording-device bias

Some stethoscopes recorded only COPD patients in the training split:

| Device | Non-COPD windows | COPD windows |
|---|---|---|
| AKGC417L | 0 | 1700 |
| Litt3200 | 0 | 133 |
| LittC2SE | 84 | 152 |
| Meditron | 257 | 263 |

A model can learn the microphone instead of the lung. All results below that are marked "shared devices" use only **Meditron and LittC2SE**, the two devices that recorded both classes (86 patients: 62 non-COPD, 24 COPD).

## Results

All numbers below come from runs in this repository.

**1. Early single split (88 / 19 / 19 patients), logistic regression, validation set**

| Setting | Patients correct |
|---|---|
| All devices | 15 of 19 |
| Shared devices, trained on all devices | 8 of 12 |
| Shared devices, trained on shared devices | 10 of 12 |

**2. CNN on the same split.** 12 of 12 validation patients (only 3 COPD). This was optimistic: early stopping used the same validation data and the sample is tiny.

**3. Held-out test set, CNN, shared devices (13 patients: 10 non-COPD, 3 COPD).** Found **0 of 3** COPD patients and 9 of 10 non-COPD patients; window-level COPD recall was 6%. The test set was used once and not retuned afterwards.

**4. Patient-level 5-fold cross-validation, shared devices, 86 patients (the most reliable estimate)**

| | Logistic regression | CNN |
|---|---|---|
| Accuracy | 0.77 | 0.83 |
| COPD patients found | 13 of 24 (recall 0.54) | 9 of 24 (recall 0.38) |
| Non-COPD patients found | 53 of 62 | 62 of 62 |
| COPD precision | 0.59 | 1.00 |
| COPD F1 | 0.57 | 0.55 |
| AUC | **0.777** | 0.693 |

Guessing "non-COPD" for everyone gives 72% accuracy (62 of 86), so the accuracy numbers flatter both models. The final app uses logistic regression because it ranks patients better and finds more COPD cases.

## Limitations

- Small data: 86 patients after device filtering, only 24 with COPD. Differences between models may be noise.
- Non-COPD patients include children and other respiratory conditions, so age and condition can act as shortcuts.
- Single public dataset, no external validation, no hyperparameter search, one random seed for cross-validation.
- The CNN architecture was not tuned.
- Recordings are clinical stethoscope audio, so phone recordings are out of scope.
- The final model was trained on all 86 patients, so example files from the dataset were part of its training data.

### Example outputs (both files were in the training data)

| File | True label | App score | Outcome |
|---|---|---|---|
| `101_1b1_Al_sc_Meditron.wav` | Non-COPD | 9% | Correct |
| `106_2b1_Pl_mc_LittC2SE.wav` | COPD | 36% | **Missed** |

## Run it

```bash
python -m venv venv
venv\Scripts\activate          # Windows
pip install -r requirements.txt
streamlit run app.py
```

`copd_model.joblib` is included, so the app runs without the dataset. To retrain, download the dataset into `data/` and run, in order:

1. `split_data.py` (patient-level split)
2. `build_dataset.py` (windows and MFCCs)
3. `cv_baseline.py` / `cv_cnn.py` (cross-validation)
4. `train_final.py` (final model)

Other scripts: `count_patients.py`, `plot_waveform.py`, `features.py`, `baseline.py`, `train_cnn.py`, `evaluate.py`, `pick_files.py`.

## Author

Aashish Kumar T
