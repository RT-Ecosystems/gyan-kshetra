import numpy as np
from .k_vector import KVector
class KnowledgeField:
    def __init__(self,dim=384,max_vectors=1000000):
        self.dim=dim;self.max_vectors=max_vectors;self.vectors={};self.global_activation=0.0
    def add_vector(self,vector,label='',confidence=1.0):
        kv=KVector(vector,label,confidence)
        if len(self.vectors)>=self.max_vectors:
            w=min(self.vectors.values(),key=lambda v:v.activation)
            del self.vectors[w.vid]
        self.vectors[kv.vid]=kv
        return kv
    def activate(self,query_vector,threshold=0.6,top_k=20):
        qv=query_vector.astype(np.float32);nq=np.linalg.norm(qv)+1e-9
        act=[]
        for kv in self.vectors.values():
            s=float(np.dot(qv,kv.vector)/(nq*np.linalg.norm(kv.vector)+1e-9))
            if s>=threshold:kv.activation=s;act.append(kv)
        act.sort(key=lambda v:v.activation,reverse=True)
        return act[:top_k]
    def spread_activation(self,source,steps=3,decay=0.7):
        active={v.vid:v for v in source};wave=list(source)
        for step in range(steps):
            nw=[];sf=decay**(step+1)
            for kv in wave:
                for c in kv.connections:
                    tid=c['target_vid']
                    if tid in self.vectors and tid not in active:
                        t=self.vectors[tid];t.activation=c['strength']*sf;active[tid]=t;nw.append(t)
            wave=nw
            if not wave:break
        r=list(active.values());r.sort(key=lambda v:v.activation,reverse=True)
        return r
    @property
    def total_vectors(self):return len(self.vectors)
    @property
    def concept_count_str(self):
        c=self.total_vectors
        if c>=1000000:return f'{c/1000000:.1f}M Concept Model'
        if c>=1000:return f'{c/1000:.1f}K Concept Model'
        return f'{c} Concept Model'