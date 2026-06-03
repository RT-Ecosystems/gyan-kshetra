import numpy as np, hashlib, time

class KVector:
    """TKF 2.0 K-Vector: Hebbian + Homeostatic Plasticity + STDP."""
    __slots__ = ("vid","vector","label","confidence","connections","activation","activation_threshold","last_activated")

    def __init__(self, vector, label="", confidence=1.0):
        self.vid = hashlib.md5(label.encode()).hexdigest()[:12] if label else hashlib.md5(vector.tobytes()).hexdigest()[:12]
        self.vector = vector.astype(np.float32)
        self.label = label
        self.confidence = confidence
        self.connections = []
        self.activation = 0.0
        self.activation_threshold = 0.2
        self.last_activated = 0.0

    def connect(self, other, strength=0.5):
        for conn in self.connections:
            if conn["target_vid"] == other.vid:
                conn["strength"] = max(0.1, min(1.0, conn["strength"] + strength * 0.1))
                return
        self.connections.append({"target_vid": other.vid, "strength": strength, "last_pre": 0.0, "last_post": 0.0})

    def cosine_similarity(self, other):
        return float(np.dot(self.vector, other.vector) / (np.linalg.norm(self.vector) * np.linalg.norm(other.vector) + 1e-9))

    def adjust_threshold(self):
        if self.activation > 0.7:
            self.activation_threshold = min(0.9, self.activation_threshold + 0.05)
        elif self.activation < 0.1:
            self.activation_threshold = max(0.05, self.activation_threshold - 0.02)

    def __repr__(self):
        return f"KVector({self.label or self.vid[:8]}, act={self.activation:.2f}, thr={self.activation_threshold:.2f})"
