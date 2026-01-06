# DATA_CARD.md: Speech Emotion Dataset

This dataset card describes the aggregation of three primary audio sources used to train and evaluate the Speech Emotion Recognition (SER) models for this project.

## 1. RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)

* **Source:** [Kaggle - RAVDESS](https://www.kaggle.com/datasets/uwrfkaggler/ravdess-emotional-speech-audio)
* **Purpose:** To provide a gender-balanced, multi-modal database of emotional speech and song.
* **Authors:** Steven R. Livingstone and Frank A. Russo.
* **Owner:** Ryerson University (now Toronto Metropolitan University).
* **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
* **Key Characteristic:** Positional filename identifiers (e.g., `03-01-06...` indicates emotion `06` / Fear).

## 2. TESS (Toronto Emotional Speech Set)

* **Source:** [Kaggle - TESS](https://www.kaggle.com/datasets/ejlok1/toronto-emotional-speech-set-tess)
* **Purpose:** To provide high-quality emotional speech stimuli modeled on the NU-6 test.
* **Authors:** Kate Dupuis and M. Kathleen Pichora-Fuller.
* **Owner:** University of Toronto, Psychology Department.
* **License:** [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
* **Key Characteristic:** Folder-based categorization with 2,800 samples from two female speakers.

## 3. EMO-DB (Berlin Database of Emotional Speech)

* **Source:** [Kaggle - EMO-DB](https://www.kaggle.com/datasets/piyushagni5/berlin-database-of-emotional-speech-emodb)
* **Purpose:** To provide a standard German-language database for emotional speech analysis.
* **Authors:** Felix Burkhardt, Astrid Paeschke, Miriam Rolfes, Walter Sendlmeier, and Benjamin Weiss.
* **Owner:** Institute of Communication Science, Technical University Berlin.
* **License:** [CC0 1.0 (Public Domain)](https://creativecommons.org/publicdomain/zero/1.0/).
* **Key Characteristic:** German utterances with emotion encoded at the 6th character of the filename.