import random

class FluidComposer:
    OPENERS = ["", "", "In essence, ", "Simply put, ", "Interestingly, "]

    def compose(self, query, active_vectors):
        if not active_vectors:
            return f"मुझे इस बारे में और जानकारी चाहिए: {query}"
        best = active_vectors[0]
        opener = random.choice(self.OPENERS)
        return f"{opener}{best.label}."
