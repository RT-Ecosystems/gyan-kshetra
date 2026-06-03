import re
from ..utils.embedding import text_to_vector

class SuperTeacher:
    def __init__(self, field):
        self.field = field
        self.curiosity_topics = {}

    def teach(self, text, domain="general"):
        sentences = re.split(r'(?<=[.!?।])\s+', text)
        added = 0
        for sent in sentences:
            sent = sent.strip()
            if len(sent) < 8: continue
            vec = text_to_vector(sent, self.field.dim)
            self.field.add_vector(vec, sent[:80], 0.8)
            added += 1
            words = set(re.findall(r'\w+', sent.lower()))
            for w in words:
                self.curiosity_topics[w] = self.curiosity_topics.get(w, 0) + 1
        return added

    def suggest_curiosity(self):
        if not self.curiosity_topics: return []
        avg = sum(self.curiosity_topics.values()) / len(self.curiosity_topics)
        return sorted([w for w, c in self.curiosity_topics.items() if c < avg * 0.5], key=lambda w: self.curiosity_topics[w])[:10]
