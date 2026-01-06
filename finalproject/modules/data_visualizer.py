import librosa
from pydub import AudioSegment
from sklearn.preprocessing import MinMaxScaler

from finalproject.modules.data_collector import data_df

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class Visualizer:
    def __init__(self, plot_type=None, sample_idx=0, HOP_LENGTH=512, FRAME_LENGTH=2048):
        self.FRAME_LENGTH = FRAME_LENGTH
        self.HOP_LENGTH = HOP_LENGTH
        self.plot_type = plot_type
        self.audio, self.sr = self.preprocess_audio(data_df.iloc[sample_idx]["path"])
        self.emotion = data_df.iloc[sample_idx]["emotion"]

        if self.plot_type == "mfcc":
            self.mfcc()
        elif self.plot_type == "zcr":
            self.zcr()
        else:
            self.rms()

    def preprocess_audio(self, path):
        _, sr = librosa.load(path)
        raw_audio = AudioSegment.from_file(path)

        samples = np.array(raw_audio.get_array_of_samples(), dtype="float32")
        trimmed, _ = librosa.effects.trim(samples, top_db=25)
        padded = (
            trimmed[:90000]
            if len(trimmed) > 90000
            else np.pad(trimmed, (0, 90000 - len(trimmed)), "constant")
        )
        return padded, sr

    def mfcc(self):
        #  Spectogram Plot
        S = librosa.feature.melspectrogram(
            y=self.audio, sr=self.sr, hop_length=self.HOP_LENGTH
        )
        mfccs = librosa.feature.mfcc(
            y=self.audio, sr=self.sr, n_mfcc=13, hop_length=self.HOP_LENGTH
        )

        fig, ax = plt.subplots(nrows=2, sharex=True)

        img = librosa.display.specshow(
            librosa.power_to_db(S, ref=np.max), x_axis="time", y_axis="mel", ax=ax[0]
        )
        fig.colorbar(img, ax=[ax[0]])
        ax[0].set(title=f"Mel spectrogram - {self.emotion}")
        ax[0].label_outer()

        img = librosa.display.specshow(mfccs, x_axis="time", ax=ax[1])
        fig.colorbar(img, ax=[ax[1]])
        ax[1].set(title="MFCC")
        plt.show()

    def zcr(self):
        # Plotting Zero Crossing Rate Feature
        zcr = librosa.feature.zero_crossing_rate(
            self.audio, frame_length=self.FRAME_LENGTH, hop_length=self.HOP_LENGTH
        )[0]
        times = librosa.frames_to_time(
            np.arange(len(zcr)), sr=self.sr, hop_length=self.HOP_LENGTH
        )

        fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        librosa.display.waveshow(self.audio, sr=self.sr, ax=ax[0])
        ax[0].set(title=f"Waveform - {self.emotion}")
        ax[1].plot(times, zcr, color="red", linewidth=2)
        ax[1].set(title="Zero Crossing Rate", ylabel="ZCR")
        plt.tight_layout()
        plt.show()

    def rms(self):
        # Plotting RMS Features
        S = librosa.magphase(
            librosa.stft(
                self.audio,
                window=np.ones,
                center=False,
                n_fft=self.FRAME_LENGTH,
                hop_length=self.HOP_LENGTH,
            )
        )[0]
        rms = librosa.feature.rms(S=S)
        times = librosa.times_like(rms)

        plt.figure(figsize=(12, 4))
        plt.semilogy(times, rms[0], label="RMS Energy", color="red", linewidth=2)
        plt.title(f"RMS Energy Over Time - {self.emotion}")
        plt.xlabel("Time (s)")
        plt.ylabel("RMS Energy (log scale)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.show()
