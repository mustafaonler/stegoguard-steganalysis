"""Modül 3b – Sınıflandırıcı: Fisher Doğrusal Ayırıcısı (FLD) topluluğu, yalnızca NumPy.

Kodovský, Fridrich & Holub (2012) "Ensemble Classifiers for Steganalysis" yaklaşımı:
JPEG steganalizinde literatürün standart sınıflandırıcısıdır.

Tek bir FLD:
  Temiz ve enfekte örneklerin ortalamalarını (μ0, μ1) ve sınıf içi saçılımı (Sw) hesaplar.
  w = (Sw + λI)⁻¹ (μ1 − μ0)  →  her görsel tek bir sayıya indirgenir: skor = w · x
  Skor eşikten büyükse "enfekte". Yani 648 boyutlu uzayda iki sınıfı en iyi ayıran
  doğrultuyu bulur.

Topluluk (ensemble):
  L tane FLD eğitilir; her biri özelliklerin rastgele bir alt kümesini (random subspace) ve
  eğitim örneklerinin rastgele bir yeniden örneklemini (bootstrap) görür. Karar çoğunluk
  oyuyla verilir. Az örnekle çok özellik olduğunda tek bir FLD'den çok daha kararlıdır:
  "Bir uzman yerine, her biri farklı ipuçlarına bakan 101 hakem."
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class FLD:
    reg: float = 1e-3
    w: np.ndarray | None = None
    b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FLD":
        x0, x1 = X[y == 0], X[y == 1]
        m0, m1 = x0.mean(axis=0), x1.mean(axis=0)
        sw = np.cov(x0, rowvar=False) + np.cov(x1, rowvar=False)
        sw = np.atleast_2d(sw)
        sw += self.reg * (np.trace(sw) / sw.shape[0] + 1e-12) * np.eye(sw.shape[0])
        self.w = np.linalg.solve(sw, m1 - m0)
        s0, s1 = x0 @ self.w, x1 @ self.w
        self.b = -_best_threshold(s0, s1)      # eşik: eğitimde hatayı en aza indiren nokta
        return self

    def decision(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w + self.b


def _best_threshold(s0: np.ndarray, s1: np.ndarray) -> float:
    """P_E = ½(yanlış alarm + kaçırma) değerini en aza indiren eşik."""
    cand = np.sort(np.concatenate([s0, s1]))
    cand = (cand[:-1] + cand[1:]) / 2 if cand.size > 1 else cand
    s0s, s1s = np.sort(s0), np.sort(s1)
    fa = 1 - np.searchsorted(s0s, cand, side="right") / s0.size      # temiz ama > eşik
    md = np.searchsorted(s1s, cand, side="right") / s1.size          # enfekte ama <= eşik
    return float(cand[np.argmin(0.5 * (fa + md))])


@dataclass
class EnsembleFLD:
    n_learners: int = 101
    subspace: int = 200
    reg: float = 1e-3
    seed: int = 0
    feature_set: str = "markov648"   # hangi özellik setiyle eğitildi (features.FEATURE_SETS)
    threshold: float = 0.5           # 'enfekte' kararı için oy eşiği (doğrulama setinde ayarlanır)
    name: str = ""                   # rapordaki adı, ör. "steghide/±1 uzmanı"
    mean: np.ndarray | None = None
    std: np.ndarray | None = None
    learners: list = field(default_factory=list)   # (özellik indeksleri, FLD)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "EnsembleFLD":
        rng = np.random.default_rng(self.seed)
        # Standartlaştırma: her özellik ortalama 0, standart sapma 1
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0)
        self.std[self.std < 1e-12] = 1.0
        Z = (X - self.mean) / self.std
        d = min(self.subspace, Z.shape[1])
        i0, i1 = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
        self.learners = []
        for _ in range(self.n_learners):
            feats = rng.choice(Z.shape[1], d, replace=False)
            boot = np.concatenate([rng.choice(i0, i0.size), rng.choice(i1, i1.size)])
            fld = FLD(self.reg).fit(Z[np.ix_(boot, feats)], y[boot])
            self.learners.append((feats, fld))
        return self

    def votes(self, X: np.ndarray) -> np.ndarray:
        """Her örnek için 'enfekte' diyen hakemlerin oranı (0..1)."""
        Z = (np.atleast_2d(X) - self.mean) / self.std
        v = np.zeros(Z.shape[0])
        for feats, fld in self.learners:
            v += fld.decision(Z[:, feats]) > 0
        return v / len(self.learners)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.votes(X) > self.threshold).astype(int)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, mean=self.mean, std=self.std, feature_set=np.array(self.feature_set),
            threshold=np.array(self.threshold), name=np.array(self.name),
            feats=np.array([f for f, _ in self.learners]),
            w=np.array([m.w for _, m in self.learners]),
            b=np.array([m.b for _, m in self.learners]))

    @classmethod
    def load(cls, path: str | Path) -> "EnsembleFLD":
        z = np.load(path)
        e = cls(n_learners=len(z["b"]), subspace=z["feats"].shape[1])
        e.mean, e.std = z["mean"], z["std"]
        e.feature_set = str(z["feature_set"]) if "feature_set" in z.files else "markov648"
        e.threshold = float(z["threshold"]) if "threshold" in z.files else 0.5
        e.name = str(z["name"]) if "name" in z.files else Path(path).stem
        e.learners = [(f, FLD(w=w, b=float(b))) for f, w, b in zip(z["feats"], z["w"], z["b"])]
        return e


def evaluate(scores: np.ndarray, y: np.ndarray, threshold: float = 0.5) -> dict:
    """Tespit metrikleri. scores: 0..1 (enfekte olma oyu), y: gerçek etiket."""
    pred = scores > threshold
    tpr = float(pred[y == 1].mean())          # tespit oranı
    fpr = float(pred[y == 0].mean())          # yanlış alarm oranı
    s0, s1 = scores[y == 0], scores[y == 1]
    # AUC: rastgele bir enfekte görselin rastgele bir temiz görselden yüksek skor alma olasılığı
    auc = float(((s1[:, None] > s0[None, :]).mean() + 0.5 * (s1[:, None] == s0[None, :]).mean()))
    return {"accuracy": float((pred == y).mean()), "detection_rate": tpr,
            "false_alarm_rate": fpr, "P_E": 0.5 * (fpr + 1 - tpr), "auc": auc}
