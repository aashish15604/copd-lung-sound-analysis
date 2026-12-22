import numpy as np
import librosa
import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

SAMPLE_RATE = 4000

def preprocess(file):
    # 1. Load and resample to 4000 Hz
    sound, _ = librosa.load(file, sr=SAMPLE_RATE)

    # 2. Keep only 100 to 1800 Hz
    band = butter(4, [100, 1800], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    sound = sosfiltfilt(band, sound)

    # 3. Scale so the loudest point is 1
    return sound / (np.max(np.abs(sound)) + 1e-8)

if __name__ == "__main__":
    file = "data/Respiratory_Sound_Database/Respiratory_Sound_Database/audio_and_txt_files/101_1b1_Al_sc_Meditron.wav"
    before, _ = librosa.load(file, sr=SAMPLE_RATE)
    after = preprocess(file)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6))
    axes[0].plot(before)
    axes[0].set_title("Before filtering")
    axes[1].plot(after)
    axes[1].set_title("After filtering and scaling")
    plt.tight_layout()
    plt.show()