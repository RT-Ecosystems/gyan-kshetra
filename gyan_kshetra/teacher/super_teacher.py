import re,hashlib,numpy as np
class SuperTeacher:
    def __init__(self,field):self.field=field
    def teach(self,text,domain='general'):
        added=0
        for sent in re.split(r'(?<=[.!?。])\s+',text):
            sent=sent.strip()
            if len(sent)<8:continue
            h=hashlib.md5(sent.encode()).hexdigest();seed=int(h,16)%(2**31)
            rng=np.random.RandomState(seed);vec=rng.randn(self.field.dim).astype(np.float32)
            kv=self.field.add_vector(vec,sent[:80],0.8);added+=1
            for other in self.field.activate(vec,threshold=0.5,top_k=5):
                if other.vid!=kv.vid:kv.connect(other,strength=kv.cosine_similarity(other))
        return added