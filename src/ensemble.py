"""Ensemble rata-rata peluang (versi 2).

Dipisah ke berkas sendiri supaya model.pkl bisa dibuka oleh aplikasi website.
"""
import numpy as np


class MeanEnsemble:
    """Rata-rata peluang beberapa model. Dipakai: LightGBM + KNN (KNN dari materi kelas, sesi 22)."""

    def __init__(self, members, names=None):
        self.members = list(members)
        self.names = list(names or [f"m{i}" for i in range(len(self.members))])

    def predict_proba(self, X):
        p = np.mean([m.predict_proba(X)[:, 1] for m in self.members], axis=0)
        return np.column_stack([1 - p, p])
