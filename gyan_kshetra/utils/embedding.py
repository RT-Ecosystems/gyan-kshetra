
"""NeuraEmbed — बिना किसी LLM/ट्रांसफॉर्मर के अर्थपूर्ण एम्बेडिंग।
कैसे काम करता है:
- हर शब्द के अक्षर n-grams (जैसे "word" → "wo","or","rd") का हैश लेता है
- समान शब्दों (जैसे "running", "runner") के वेक्टर पास-पास होते हैं
- वाक्य का वेक्टर = शब्द वेक्टरों का भारित औसत
यह पूरी तरह LLM-फ्री है — केवल हैशिंग + गणित।"""
import hashlib, numpy as np, re

def _word_to_vec(word: str, dim: int = 384) -> np.ndarray:
    """एक शब्द का वेक्टर बनाएँ — अक्षर n-grams के हैश से।"""
    word = word.lower().strip()
    if len(word) < 2:
        h = hashlib.md5(word.encode()).hexdigest()
        seed = int(h, 16) % (2**31)
        rng = np.random.RandomState(seed)
        return rng.randn(dim).astype(np.float32)
    
    vec = np.zeros(dim, dtype=np.float32)
    # अक्षर n-grams (2, 3, 4 अक्षरों के)
    for n in [2, 3, 4]:
        for i in range(len(word) - n + 1):
            gram = word[i:i+n]
            h = hashlib.md5(gram.encode()).hexdigest()
            seed = int(h, 16) % (2**31)
            rng = np.random.RandomState(seed)
            vec += rng.randn(dim).astype(np.float32) * (0.5 if n == 2 else (0.3 if n == 3 else 0.2))
    
    # L2 सामान्यीकरण
    norm = np.linalg.norm(vec) + 1e-9
    return vec / norm

def text_to_vector(text: str, dim: int = 384) -> np.ndarray:
    """टेक्स्ट → सदिश। NeuraEmbed: शब्द वेक्टरों का भारित औसत।"""
    words = re.findall(r'\w+', text.lower())
    if not words:
        h = hashlib.md5(text.encode()).hexdigest()
        seed = int(h, 16) % (2**31)
        rng = np.random.RandomState(seed)
        return rng.randn(dim).astype(np.float32)
    
    vec = np.zeros(dim, dtype=np.float32)
    for i, word in enumerate(words):
        wv = _word_to_vec(word, dim)
        # पहले शब्दों को थोड़ा अधिक भार (वे सामान्यतः अधिक महत्वपूर्ण होते हैं)
        weight = 1.0 if i < 3 else 0.7
        vec += wv * weight
    
    # L2 सामान्यीकरण
    norm = np.linalg.norm(vec) + 1e-9
    return vec / norm

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
