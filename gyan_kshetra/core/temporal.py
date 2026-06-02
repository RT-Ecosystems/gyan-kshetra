import time
class TemporalCoding:
    def __init__(self,max_history=1000):self.history=[];self.max_history=max_history
    def record(self,kv):self.history.append((time.time(),kv.vid));self.history=self.history[-self.max_history:]
    def get_recent_sequence(self,n=10):return [vid for _,vid in self.history[-n:]]
    def clear(self):self.history.clear()