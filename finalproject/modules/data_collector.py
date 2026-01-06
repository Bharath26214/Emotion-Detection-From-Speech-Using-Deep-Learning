import pandas as pd
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Dataset Paths
EMODB_PATH = PROJECT_ROOT / "data/EMO-DB"
RAVDESS_PATH = PROJECT_ROOT / "data/RAVDESS/audio_speech_actors_01-24"
TESS_PATH = PROJECT_ROOT / "data/TESS"


class RAVDESS:
    def __init__(self, path: Path):
        self.path = path
        self.path_list = []
        self.emotion_list = []

        # Custom Mapping
        self.code_to_emotion = {
            "01": "neutral",
            "03": "happy",
            "04": "sad",
            "05": "angry",
            "06": "fear",
            "07": "disgust",
        }

    def collect_data(self):
        for actor_dir in self.path.iterdir():
            if actor_dir.is_dir():
                for audio_file in actor_dir.glob("*.wav"):
                    code = audio_file.stem.split("-")[2]
                    if code in self.code_to_emotion:
                        self.path_list.append(str(audio_file))
                        self.emotion_list.append(self.code_to_emotion[code])

        return pd.DataFrame({"path": self.path_list, "emotion": self.emotion_list})


class TESS:
    def __init__(self, path: Path):
        self.path = path
        self.path_list = []
        self.emotion_list = []

        # Custom Mapping
        self.code_to_emotion = {
            "happy": "happy",
            "neutral": "neutral",
            "sad": "sad",
            "Sad": "sad",
            "angry": "angry",
            "fear": "fear",
            "disgust": "disgust",
        }

    def collect_data(self):
        for emotion_dir in self.path.iterdir():
            if emotion_dir.is_dir():
                for audio_file in emotion_dir.glob("*.wav"):
                    code = audio_file.stem.split("_")[2]
                    if code in self.code_to_emotion:
                        self.path_list.append(str(audio_file))
                        self.emotion_list.append(self.code_to_emotion[code])

        return pd.DataFrame({"path": self.path_list, "emotion": self.emotion_list})


class EMODB:
    def __init__(self, path: Path):
        self.path = path
        self.path_list = []
        self.emotion_list = []

        # Custom Mapping
        self.code_to_emotion = {
            "W": "angry",
            "E": "disgust",
            "A": "fear",
            "F": "happy",
            "T": "sad",
            "N": "neutral",
        }

    def collect_data(self):
        for audio_file in self.path.glob("*.wav"):
            code = audio_file.stem[-2]
            if code in self.code_to_emotion:
                self.path_list.append(str(audio_file))
                self.emotion_list.append(self.code_to_emotion[code])

        return pd.DataFrame({"path": self.path_list, "emotion": self.emotion_list})


# Cumulative Data collection
data_df = pd.concat(
    [
        RAVDESS(RAVDESS_PATH).collect_data(),
        TESS(TESS_PATH).collect_data(),
        EMODB(EMODB_PATH).collect_data(),
    ],
    ignore_index=True,
)
