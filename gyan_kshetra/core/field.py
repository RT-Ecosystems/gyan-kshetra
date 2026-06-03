import numpy as np, time
from .k_vector import KVector

class KnowledgeField:
    """TKF 2.0: Hebbian Learning, Pruning, STDP."""
    def __init__(self, dim=100, max_vectors=1_000_000):
        self.dim = dim
        self.max_vectors = max_vectors
        self.vectors = {}
        self.global_activation = 0.0
        self.sleep_interval = 1000
        self._add_count = 0

    def add_vector(self, vector, label="", confidence=1.0):
        kv = KVector(vector, label, confidence)
        if len(self.vectors) >= self.max_vectors:
            weakest = min(self.vectors.values(), key=lambda v: sum(c["strength"] for c in v.connections) if v.connections else 0.0)
            del self.vectors[weakest.vid]
        self.vectors[kv.vid] = kv
        self._add_count += 1
        if self._add_count % self.sleep_interval == 0:
            self.sleep()
        return kv

    def activate(self, query_vector, threshold=0.3, top_k=10):
        qv = query_vector.astype(np.float32)
        nq = np.linalg.norm(qv) + 1e-9
        now = time.time()
        activated = []
        for kv in self.vectors.values():
            sim = float(np.dot(qv, kv.vector) / (nq * np.linalg.norm(kv.vector) + 1e-9))
            if sim >= threshold and sim >= kv.activation_threshold:
                kv.activation = sim
                kv.last_activated = now
                kv.adjust_threshold()
                activated.append(kv)
        activated.sort(key=lambda v: v.activation, reverse=True)
        top = activated[:top_k]
        for i, kv1 in enumerate(top):
            for kv2 in top[i+1:]:
                kv1.connect(kv2, strength=0.05)
        return top

    def spread_activation(self, source_vectors, steps=3, decay=0.7):
        active_set = {v.vid: v for v in source_vectors}
        current_wave = list(source_vectors)
        now = time.time()
        for step in range(steps):
            next_wave = []
            sf = decay ** (step + 1)
            for kv in current_wave:
                for conn in kv.connections:
                    tid = conn["target_vid"]
                    if tid in self.vectors and tid not in active_set:
                        target = self.vectors[tid]
                        if kv.last_activated > target.last_activated and conn["last_pre"] < kv.last_activated:
                            conn["strength"] = min(1.0, conn["strength"] + 0.02)
                            conn["last_pre"] = kv.last_activated
                        elif target.last_activated > kv.last_activated and conn["last_post"] < target.last_activated:
                            conn["strength"] = max(0.1, conn["strength"] - 0.01)
                            conn["last_post"] = target.last_activated
                        target.activation = conn["strength"] * sf
                        target.last_activated = now
                        target.adjust_threshold()
                        active_set[tid] = target
                        next_wave.append(target)
            current_wave = next_wave
            if not current_wave:
                break
        result = list(active_set.values())
        result.sort(key=lambda v: v.activation, reverse=True)
        return result

    def sleep(self):
        for kv in self.vectors.values():
            kv.connections = [c for c in kv.connections if c["strength"] > 0.15]
        if len(self.vectors) > self.max_vectors * 0.9:
            to_delete = [vid for vid, kv in self.vectors.items() if kv.confidence < 0.3 and (time.time() - kv.last_activated) > 3600]
            for vid in to_delete:
                del self.vectors[vid]
        print(f"🌙 Sleep cycle: {len(self.vectors)} vectors remaining, pruned weak connections.")

    @property
    def total_vectors(self):
        return len(self.vectors)

    @property
    def concept_count_str(self):
        c = self.total_vectors
        if c >= 1_000_000: return f"{c/1_000_000:.1f}M Concept Model"
        if c >= 1_000: return f"{c/1_000:.1f}K Concept Model"
        return f"{c} Concept Model"
