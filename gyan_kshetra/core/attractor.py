class AttractorState:
    def __init__(self,name,vectors,strength=0.5):
        self.name=name;self.vectors=vectors;self.strength=strength;self.use_count=0
    def activate(self,boost=0.1):
        self.strength=min(1.0,self.strength+boost);self.use_count+=1
        for kv in self.vectors:kv.activation=self.strength
    def weaken(self,decay=0.01):self.strength=max(0.0,self.strength-decay)