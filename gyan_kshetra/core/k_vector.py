import numpy as np, hashlib
class KVector:
    __slots__=('vid','vector','label','confidence','connections','activation')
    def __init__(self,vector,label='',confidence=1.0):
        self.vid=hashlib.md5(label.encode()).hexdigest()[:12] if label else hashlib.md5(vector.tobytes()).hexdigest()[:12]
        self.vector=vector.astype(np.float32);self.label=label;self.confidence=confidence;self.connections=[];self.activation=0.0
    def connect(self,other,strength=0.5):self.connections.append({'target_vid':other.vid,'strength':strength})
    def cosine_similarity(self,other):
        return float(np.dot(self.vector,other.vector)/(np.linalg.norm(self.vector)*np.linalg.norm(other.vector)+1e-9))