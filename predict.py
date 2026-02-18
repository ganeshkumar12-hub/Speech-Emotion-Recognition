import numpy as np
import librosa
from tensorflow.keras.models import load_model

MODEL_PATH = "models/speech_emotion_model.h5"

def extract_features(file_path):
    audio, sample_rate = librosa.load(file_path, duration=3, offset=0.5)
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)
    return mfcc

model = load_model(MODEL_PATH)

file_path = "test.wav"

features = extract_features(file_path)
features = np.expand_dims(features, axis=0)
features = features[..., np.newaxis]

prediction = model.predict(features)
emotion_index = np.argmax(prediction)

emotions = ["angry", "happy", "sad", "neutral"]

print("Predicted Emotion:", emotions[emotion_index])
