from .base_agent import BaseRAGAgent

class HRAgent(BaseRAGAgent):
    def __init__(self, data_path="data/hr_docs", index_path="indexes/hr_index", persist=True, k=4):
        super().__init__(data_path, index_path, persist, k)

    def run(self, query: str) -> str:
        prompt_preface = "You are an HR assistant for the company. Answer succinctly and cite policy when relevant.\n"
        return super().run(prompt_preface + query)