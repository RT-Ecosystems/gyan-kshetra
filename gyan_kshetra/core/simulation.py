import numpy as np
from ..utils.embedding import text_to_vector
class FieldSimulation:
    def __init__(self,field):self.field=field
    def extrapolate(self,query,field_instance,steps=5):
        qv=text_to_vector(query,dim=field_instance.dim)
        active=field_instance.activate(qv,threshold=0.4,top_k=10)
        all_activated=list(active)
        for _ in range(steps):
            active=field_instance.spread_activation(active,steps=1,decay=0.6)
            all_activated.extend(active)
        unique={v.vid:v for v in all_activated}.values()
        return sorted(unique,key=lambda v:v.activation,reverse=True)[:20]