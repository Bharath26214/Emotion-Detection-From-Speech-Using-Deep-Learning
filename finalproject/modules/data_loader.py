import os
import numpy as np
import torch
from torch.utils.data import Dataset
import librosa

# Emotion Mapper
emotion_to_code = {
    "neutral": 0,
    "happy": 1,
    "sad": 2,
    "angry": 3,
    "fear": 4,
    "disgust": 5,
}


def encode(label):
    return emotion_to_code[label]


class AudioDataset(Dataset):
    def __init__(
        self,
        df,
        frame_length=2048,
        hop_length=512,
        sr=16000,
        max_audio_len=180000,
        n_mfcc=13,
    ):
        self.frame_length = frame_length
        self.hop_length = hop_length
        self.sr = sr
        self.max_audio_len = max_audio_len
        self.n_mfcc = n_mfcc

        self.samples = []

        for row in df.itertuples(index=False):
            self.samples.append((row.path, row.emotion, "orig"))
            self.samples.append((row.path, row.emotion, "pitch"))
            self.samples.append((row.path, row.emotion, "noise"))

    def __len__(self):
        return len(self.samples)

    def _load_audio(self, path):
        # Preprocessing audio Files
        y, _ = librosa.load(path, sr=self.sr)
        y, _ = librosa.effects.trim(y, top_db=25)

        if len(y) > self.max_audio_len:
            y = y[: self.max_audio_len]
        else:
            y = np.pad(y, (0, self.max_audio_len - len(y)))

        return y

    def _augment(self, y, aug_type):
        # Augmenting Data
        if aug_type == "pitch":
            return librosa.effects.pitch_shift(y, sr=self.sr, n_steps=2)

        if aug_type == "noise":
            noise = np.random.normal(0, 0.003, y.shape)
            return y + noise

        return y

    def _extract_features(self, y):
        # Extracting Acoustic Featuresa
        zcr = librosa.feature.zero_crossing_rate(
            y, frame_length=self.frame_length, hop_length=self.hop_length
        )
        rms = librosa.feature.rms(
            y=y, frame_length=self.frame_length, hop_length=self.hop_length
        )
        mfcc = librosa.feature.mfcc(
            y=y, sr=self.sr, n_mfcc=self.n_mfcc, hop_length=self.hop_length
        )

        zcr = zcr.T
        rms = rms.T
        mfcc = mfcc.T

        X = np.concatenate([zcr, rms, mfcc], axis=1)
        return X.astype(np.float32)

    def __getitem__(self, idx):
        path, emotion, aug_type = self.samples[idx]

        y = self._load_audio(path)
        y = self._augment(y, aug_type)

        X = self._extract_features(y)

        label = torch.tensor(encode(emotion), dtype=torch.long)
        X = torch.tensor(X, dtype=torch.float32)

        return X, label
