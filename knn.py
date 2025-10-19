from typing import List, Tuple
import os
import librosa
import numpy as np
import glob
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)


class KNNClassifier:
    def __init__(self, training_path: str, labels: List[str], target_sr: int):
        self.training_path = training_path
        self.target_sr = target_sr
        self.labels = labels
        self.n_mfcc = 13
        self.knn = None

    def load(self, path: str) -> np.ndarray:
        y_audio, sr = librosa.load(path, sr=self.target_sr)

        # Ekstraksi MFCC
        mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=self.n_mfcc)

        # Ambil rata-rata tiap koefisien (jadi 13 angka)
        mfcc_mean = np.mean(mfcc, axis=1)
        return mfcc_mean

    def fit(self):
        X_train = []
        y_train = []
        for lab in self.labels:
            wavs = sorted(glob.glob(os.path.join(self.training_path, lab, "*.wav")))
            for w in wavs:
                try:
                    XLabel = self.load(w)
                    X_train.append(XLabel)
                    y_train.append(lab)
                except Exception as e:
                    print(f"[WARN] Gagal proses {w}: {e}")

        self.knn = KNeighborsClassifier(n_neighbors=3)
        self.knn.fit(X_train, y_train)

    def predict(self, path) -> str:
        y_audio, sr = librosa.load(path, sr=self.target_sr)
        mfcc = librosa.feature.mfcc(y=y_audio, sr=sr, n_mfcc=self.n_mfcc)
        mfcc_mean = np.mean(mfcc, axis=1).reshape(1, -1)
        if self.knn is None:
            return ""
        return self.knn.predict(mfcc_mean)[0]

    def evaluate(self, test_dir: str):
        X_test = []
        y_test = []
        for lab in self.labels:
            wavs = sorted(glob.glob(os.path.join(test_dir, lab, "*.wav")))
            for w in wavs:
                try:
                    XLabel = self.load(w)
                    X_test.append(XLabel)
                    y_test.append(lab)
                except Exception as e:
                    print(f"[WARN] Gagal proses {w}: {e}")

        # Prediksi
        if self.knn is not None:
            y_pred = self.knn.predict(X_test)

            # Akurasi
            print("Akurasi:", accuracy_score(y_test, y_pred))

            # Precision, Recall, F1 (macro jika multi-class)
            print(
                "Precision (macro):", precision_score(y_test, y_pred, average="macro")
            )
            print("Recall (macro):   ", recall_score(y_test, y_pred, average="macro"))
            print("F1 (macro):       ", f1_score(y_test, y_pred, average="macro"))

            # atau lebih lengkap lagi:
            print("\n=== CLASSIFICATION REPORT ===")
            print(classification_report(y_test, y_pred))
