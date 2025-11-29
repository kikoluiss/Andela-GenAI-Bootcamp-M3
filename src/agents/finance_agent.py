from .base_agent import BaseRAGAgent

class FinanceAgent(BaseRAGAgent):
    def __init__(self, data_path="data/finance_docs", index_path="indexes/finance_index", persist=True, k=4):
        super().__init__(data_path, index_path, persist, k)

    def run(self, query: str) -> str:
        prompt_preface = "You are a finance assistant. Be careful with numbers and reference policies precisely. If a calculation is required, show your steps.\n"
        return super().run(prompt_preface + query)
