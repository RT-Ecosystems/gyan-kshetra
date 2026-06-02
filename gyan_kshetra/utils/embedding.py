import hashlib,numpy as np
def text_to_vector(text,dim=384):
    h=hashlib.md5(text.encode()).hexdigest();seed=int(h,16)%(2**31)
    rng=np.random.RandomState(seed);return rng.randn(dim).astype(np.float32)
def cosine_similarity(a,b):
    return float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-9))