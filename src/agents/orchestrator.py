from typing import Callable, Dict
from agents.hr_agent import HRAgent
from agents.tech_agent import TechAgent
from agents.finance_agent import FinanceAgent
from langfuse_init import get_langfuse

class Orchestrator:
    def __init__(self, classifier: Callable[[str], str]=None, agents: Dict[str, object]=None):
        self.classifier = classifier or self.default_classifier
        self._agent_builders = agents or {
            "hr": lambda: HRAgent(),
            "tech": lambda: TechAgent(),
            "finance": lambda: FinanceAgent()
        }
        self._agents = {}
        self.langfuse = get_langfuse()

    def default_classifier(self, query: str) -> str:
        q = query.lower()
        hr_keywords = ["payroll", "vacation", "benefit", "salary", "pay"]
        tech_keywords = ["server", "error", "bug", "install", "deploy", "crash"]

        for w in hr_keywords:
            if w in q:
                return "hr"
        for w in tech_keywords:
            if w in q:
                return "tech"
        return "finance"

    def get_agent(self, intent: str):
        if intent in self._agents:
            return self._agents[intent]
        if intent in self._agent_builders:
            agent = self._agent_builders[intent]()
            self._agents[intent] = agent
            return agent
        return None

    def route(self, query: str):
        with self.langfuse.start_as_current_span(
            name="orchestrator_route",
            input={"query": query}
        ) as route_trace:
            intent = self.classifier(query)
            agent = self.get_agent(intent)

            if not agent:
                route_trace.update(output={"error": "No agent for intent", "intent": intent})
                return {"error": "No agent for intent", "intent": intent}

            answer = agent.run(query)
            route_trace.update(output={"intent": intent, "answer": answer})
            return {"intent": intent, "answer": answer}
