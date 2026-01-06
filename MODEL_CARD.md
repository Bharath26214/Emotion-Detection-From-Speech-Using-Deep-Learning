# Model Card


### Problem Type: Classification

### Model-1: Convolutional Neural Network (CNN)

### Model Architecture:
This model is trained on the three datasets **RAVDESS**, **TESS** and **EMODB** for the classification of 6 different types of emotions

- Two CNN Layers connected to a fully connected dense layer with Relu activation function and Batch Normalization layers to stablize gradients.

### Final Metrics:
- **Training Accuracy**: 78.64%
- **Training Loss**: 0.6543
- **Testing Accuracy**: 66.07%
- **Testing Loss**: 0.9707

### Training Details:
- **Dataset**:
  - RAVDESS, TESS, EMODB datasets from Kaggle
  - The dataset was split into training and test sets.

- **Training Settings**:
  - Optimizer: Adam
  - Learning Rate: 0.001
  - Number of Epochs: 50

- **Augmentation**:
  - The audio files are augmented by adding gaussian noise and pitch shift to the original files.

- **Features**:
  - Three acoustic features namely, Mel Frequency for Cepstral Coefficients (MFCC), Zero Crossing Rate(ZCR) and Root Mean Squared Energy (RMS Energy) are considered.

- **Device**:
  - Training and evaluation were conducted on a device with CUDA support when available.


### Model-2: Transformed Based Encoder 

### Model Architecture:
This model is trained on the three datasets **RAVDESS**, **TESS** and **EMODB** for the classification of 6 different types of emotions

- One Fully Connected Layer connected to 2 Encoder Layers with self-attention mechanism connected to fully connected neural network with Adaptive Average pooling Layer.

### Final Metrics:
- **Training Accuracy**: 90.15%
- **Training Loss**: 0.2547
- **Testing Accuracy**: 84.40%
- **Testing Loss**: 0.4157

### Training Details:
- **Dataset**:
  - RAVDESS, TESS, EMODB datasets from Kaggle
  - The dataset was split into training and test sets.

- **Training Settings**:
  - Optimizer: Adam
  - Learning Rate: 0.001
  - Number of Epochs: 30

- **Augmentation**:
  - The audio files are augmented by adding gaussian noise and pitch shift to the original files.

- **Features**:
  - Three acoustic features namely, Mel Frequency for Cepstral Coefficients (MFCC), Zero Crossing Rate(ZCR) and Root Mean Squared Energy (RMS Energy) are considered.

- **Device**:
  - Training and evaluation were conducted on a device with CUDA support when available.
