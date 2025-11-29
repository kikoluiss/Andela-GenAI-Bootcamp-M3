from .base_agent import BaseRAGAgent

class TechAgent(BaseRAGAgent):
    def __init__(self, data_path="data/tech_docs", index_path="indexes/tech_index", persist=True, k=4):
        super().__init__(data_path, index_path, persist, k)

    def run(self, query: str) -> str:
        prompt_preface = "You are a technical support assistant. Provide step-by-step troubleshooting and include any commands or logs formatting as code blocks when relevant.\n"
        return super().run(prompt_preface + query)
