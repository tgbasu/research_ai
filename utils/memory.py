class ConversationMemory:
    def __init__(self, max_history=5):
        self.history = []
        self.max_history = max_history

    def add(self, role: str, content: str):
        self.history.append({"role": role, "content": content})

        # keep only last N
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def get_context(self) -> str:
        context = ""
        for msg in self.history:
            context += f"{msg['role']}: {msg['content']}\n"
        return context

    def enhance_query(self, query: str) -> str:
        context = self.get_context()
        if context:
            return f"""
                Previous conversation:
                {context}

                Current question:
                {query}
            """
        return query