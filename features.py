from pathlib import Path
import librosa
import librosa.display
import matplotlib.pyplot as plt
from preprocess import preprocess, SAMPLE_RATE

def get_mfcc(sound):
    return librosa.feature.mfcc(
        y=sound, sr=SAMPLE_RATE, n_mfcc=20,
        n_fft=512, hop_length=128, n_mels=40, fmin=100, fmax=1800)

if __name__ == "__main__":
    fig, axes = plt.subplots(2, 1, figsize=(12, 6))

    for ax, patient_id, title in zip(axes, [104, 101], ["COPD", "Non-COPD"]):
        file = sorted(Path("data").rglob(f"{patient_id}_*.wav"))[0]
        window = preprocess(file)[:5 * SAMPLE_RATE]   # first 5 seconds
        mfcc = get_mfcc(window)
        print(title, mfcc.shape)

        image = librosa.display.specshow(
            mfcc[1:], sr=SAMPLE_RATE, hop_length=128, x_axis="time", ax=ax)
        ax.set_title(title)
        fig.colorbar(image, ax=ax)

    plt.tight_layout()
    plt.show()