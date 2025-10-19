import os
import glob
import numpy as np
import soundfile as sf
from typing import Tuple, List, Dict
import librosa


class TemplateMatchingMFCC:
    def __init__(self, training_path: str, labels: List[str], target_sr: int):
        self.training_path = training_path
        self.target_sr = target_sr
        self.labels = labels
        self.centroids: Dict[str, np.ndarray] = {}
        self.n_mfcc = 13
        self.n_fft = 512
        self.hop_length = 160
        self.win_length = 400

    def load(self, path: str) -> Tuple[np.ndarray, int]:
        y, sr = sf.read(path, always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)  # ke mono
        if sr != self.target_sr:
            y = librosa.resample(y, orig_sr=sr, target_sr=self.target_sr)
            sr = self.target_sr

        # Normalisasi sederhana agar skala konsisten
        if np.max(np.abs(y)) > 0:
            y = y / np.max(np.abs(y))
        return y, sr

    def extract_features(
        self,
        y: np.ndarray,
        sr: int,
    ) -> np.ndarray:
        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=self.n_mfcc,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
        )
        return mfcc

    def summarize_mfcc(self, mfcc: np.ndarray) -> np.ndarray:
        mean = np.mean(mfcc, axis=1)  # shape [n_mfcc]
        std = np.std(mfcc, axis=1)  # shape [n_mfcc]
        feat = np.concatenate([mean, std], axis=0)  # shape [2*n_mfcc]
        return feat

    def fit(self):
        centroids = {}

        for lab in self.labels:
            wavs = sorted(glob.glob(os.path.join(self.training_path, lab, "*.wav")))
            feats = []
            for w in wavs:
                try:
                    y, s = self.load(w)
                    mfcc = self.extract_features(y, s)
                    feat = self.summarize_mfcc(mfcc)
                    feats.append(feat)
                except Exception as e:
                    print(f"[WARN] Gagal proses {w}: {e}")
            if len(feats) == 0:
                raise ValueError(
                    f"Tidak ada file .wav untuk label '{lab}' di {self.training_path}/{lab}"
                )
            feats = np.stack(feats, axis=0)  # [N, 2*n_mfcc]
            centroid = np.mean(feats, axis=0)  # rata-rata
            centroids[lab] = centroid
            print(
                f"[INFO] Label '{lab}': {len(wavs)} file, centroid dim={centroid.shape[0]}"
            )
        self.centroids = centroids

    def predict(self, path: str) -> str:
        y, s = self.load(path)
        mfcc = self.extract_features(y, s)
        feat = self.summarize_mfcc(mfcc)

        dists = {}
        for lab, c in self.centroids.items():
            d = np.linalg.norm(feat - c)
            dists[lab] = float(d)

        pred = min(dists.items(), key=lambda kv: kv[1])[0]
        print(f"[INFO] Path: {path}, Jarak  :{dists}")
        return pred

    def evaulate(
        self,
        test_dir: str,
    ) -> None:
        """
        Evaluasi cepat: asumsikan test_dir/label/*.wav
        Cetak akurasi dan contoh prediksi yang salah.
        """
        y_true, y_pred = [], []
        for lab in self.centroids.keys():
            files = sorted(glob.glob(os.path.join(test_dir, lab, "*.wav")))
            for f in files:
                y_true.append(lab)
                pred = self.predict(f)
                y_pred.append(pred)

        # Hitung akurasi
        correct = sum(t == p for t, p in zip(y_true, y_pred))
        acc = correct / max(1, len(y_true))
        print("\n=== HASIL EVALUASI ===")
        print(f"Jumlah sampel: {len(y_true)}")
        print(f"Akurasi      : {acc:.3f}")

        # Tampilkan beberapa kesalahan
        print("\nContoh prediksi salah (maks 10):")
        shown = 0
        for t, p in zip(y_true, y_pred):
            if t != p:
                print(f"  True: {t} | Pred: {p}")
                shown += 1
                if shown >= 10:
                    break
