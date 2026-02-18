# Speech-Emotion-Recognition
🎙️ Speech Emotion Recognition system using CNN and Librosa to classify audio into Angry, Sad, Happy, and Neutral emotions, deployed with a Streamlit web interface.

A Speech Emotion Recognition (SER) system that predicts human emotions from audio clips using Deep Learning.

## 🚀 Project Overview

This project classifies speech audio into four emotional categories:

- Angry
- Sad
- Happy
- Neutral

The system uses audio signal processing techniques and a 1D Convolutional Neural Network (CNN) built using TensorFlow/Keras. A Streamlit web app is provided for real-time emotion prediction from uploaded audio files.

---

## 🧠 Dataset

- Dataset Used: RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song)
- Total Samples Used: 672 (Filtered for 4 emotions)
- Format: `.wav` files
- Actors: 24 professional actors

---

## 🛠️ Tech Stack

- Python
- TensorFlow / Keras
- Librosa
- Scikit-learn
- NumPy
- Streamlit
- Matplotlib

---

## 🔬 Feature Extraction

Audio features extracted:

- MFCC (Mel-Frequency Cepstral Coefficients)

Each audio clip is:
- Loaded using Librosa
- Trimmed to 3 seconds
- Converted into feature vectors
- Used for CNN training

---

## 🏗️ Model Architecture

- 1D Convolutional Layer
- MaxPooling Layer
- Dropout Layer
- Fully Connected Dense Layer
- Softmax Output Layer (4 classes)

### Final Validation Accuracy:
~63%

---
## 📂 Project Structure
SpeechEmotionRecognition/
│
├── dataset/ # RAVDESS dataset (Actor_01 - Actor_24)
├── models/
│ └── speech_emotion_model.h5
│
├── train.py # Model training script
├── app.py # Streamlit prediction app
├── predict.py # Single file prediction script
├── requirements.txt
└── README.md

