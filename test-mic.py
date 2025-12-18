import sounddevice as sd
from scipy.io.wavfile import write
import librosa
import numpy as np
import joblib

SR = 22050

def extract_features(path):
    y, sr = librosa.load(path, sr=SR)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    return np.hstack((mfcc.mean(axis=1), mfcc.std(axis=1)))

print("Recording...")
audio = sd.rec(int(3 * SR), samplerate=SR, channels=1)
sd.wait()
write("test.wav", SR, audio)

model = joblib.load("emotion_model.pkl")
feat = extract_features("test.wav")

print("Prediction:", model.predict([feat])[0])