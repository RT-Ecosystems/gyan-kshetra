import random
class FluidComposer:
    OPENERS=['','','In essence, ','Simply put, ','Interestingly, ']
    CONNECTORS=['and','moreover','furthermore','in addition','also']
    def compose(self,query,active_vectors):
        if not active_vectors:return f'मुझे इस बारे में और जानकारी चाहिए: {query}'
        response=random.choice(self.OPENERS)
        for i,kv in enumerate(active_vectors[:5]):
            if i>0:response+=random.choice(self.CONNECTORS)+', '
            response+=kv.label+'. '
        return response.strip()
    def generate_novel(self,prompt,vectors,length=300):
        parts=[f'यह कहानी है {prompt} की।']
        for kv in vectors[:10]:parts.append(kv.label+'।')
        return '\n\n'.join(parts)