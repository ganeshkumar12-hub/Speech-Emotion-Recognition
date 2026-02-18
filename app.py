import streamlit as st
import numpy as np
import librosa
from tensorflow.keras.models import load_model

MODEL_PATH = "models/speech_emotion_model.h5"

@st.cache_resource
def load_trained_model():
    return load_model(MODEL_PATH)

model = load_trained_model()

def extract_features(file):
    audio, sample_rate = librosa.load(file, duration=3, offset=0.5)
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40).T, axis=0)
    return mfcc

st.title("Speech Emotion Recognition")
st.write("Upload WAV file to predict emotion")

audio_file = st.file_uploader("Upload Audio", type=["wav"])

if audio_file is not None:
    st.audio(audio_file)
    
    features = extract_features(audio_file)
    features = np.expand_dims(features, axis=0)
    features = features[..., np.newaxis]

    prediction = model.predict(features)
    emotion_index = np.argmax(prediction)

    emotions = ["angry", "happy", "sad", "neutral"]

    st.success(f"Predicted Emotion: {emotions[emotion_index]}")
