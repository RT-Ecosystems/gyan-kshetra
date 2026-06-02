
"""SuperTeacher — डेटा से K-Vectors बनाता और सिखाता है।"""
import re
from ..utils.embedding import text_to_vector

class SuperTeacher:
    def __init__(self, field):
        self.field = field

    def teach(self, text: str, domain: str = "general") -> int:
        sentences = re.split(r'(?<=[.!?।])\s+', text)
        added = 0
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 8:
                continue
            vec = text_to_vector(sent, self.field.dim)
            label = sent[:80]
            kv = self.field.add_vector(vec, label, confidence=0.8)
            added += 1
            similar = self.field.activate(vec, threshold=0.5, top_k=5)
            for other in similar:
                if other.vid != kv.vid:
                    kv.connect(other, strength=kv.cosine_similarity(other))
        return added
