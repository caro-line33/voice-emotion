import os
import numpy as np
import librosa
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report
import joblib

DATA_DIR = "Audio_Speech_Actors_01-24"

EMOTION_MAP = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgusts",
    "08": "surprised"
}

# FEATURE EXTRACTION
def extract_features(path):
    y, sr = librosa.load(path, sr=22050) # shape (N,), dtype=float
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13) # shape (13, T), dtype=float
    return np.hstack([mfcc.mean(axis=1), mfcc.std(axis=1)]) # shape (26, ) dtype = float

# LOAD DATA
X, y = [], []

for root, _, files in os.walk(DATA_DIR):
    for file in files:
        if not file.endswith(".wav"):
            continue

        emotion_code = file.split("-")[2]
        if emotion_code not in EMOTION_MAP:
            continue

        path = os.path.join(root, file)
        X.append(extract_features(path))
        y.append(EMOTION_MAP[emotion_code])

X = np.array(X)

print(f"Loaded {len(X)} samples")

# TRAIN / TEST
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", SVC(kernel="rbf"))
])

model.fit(X_train, y_train)

# EVALUATION
y_pred = model.predict(X_test)
print(classification_report(y_test, y_pred))

joblib.dump(model, "emotion_model.pkl")
print("Model saved to emotion_model.pkl")