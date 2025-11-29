import os
from typing import Dict, Any
from langfuse import Langfuse
from langfuse.langchain import CallbackHandler
from langfuse_init import get_langfuse

from dotenv import load_dotenv

load_dotenv()

class EvaluatorAgent:
    def __init__(self):
        self.langfuse = get_langfuse()
        self.callback = CallbackHandler()    

    def evaluate(self, query: str, response: str, expected_answer: str = None) -> Dict[str, Any]:
        with self.langfuse.start_as_current_span(
            name="response_evaluation",
            input={"query": query, "response": response, "expected_answer": expected_answer},
        ) as trace:

            # --- Metric Definitions ---
            # You can extend these with custom weights or additional metrics.
            metrics = {
                "correctness": self._score_correctness(response, expected_answer),
                "helpfulness": self._score_helpfulness(response),
                "clarity": self._score_clarity(response),
                "tone": self._score_tone(response),
            }

            # --- Submit scores to Langfuse ---
            for name, value in metrics.items():
                trace.score(name=name, value=value, comment=f"Auto-evaluated metric: {name}")

            trace.update(output={"metrics": metrics})
            return {"trace_id": trace.id, "scores": metrics}

    # --- Internal Scoring Logic ---
    def _score_correctness(self, response: str, expected: str = None) -> float:
        """Basic correctness metric using heuristic string comparison."""
        if not expected:
            return 0.5  # Neutral when no reference
        overlap = len(set(response.lower().split()) & set(expected.lower().split()))
        return round(min(1.0, overlap / max(1, len(expected.split()))), 2)

    def _score_helpfulness(self, response: str) -> float:
        """Checks presence of actionable language and structure."""
        helpful_keywords = ["should", "recommended", "steps", "ensure", "process", "action"]
        count = sum(k in response.lower() for k in helpful_keywords)
        return round(min(1.0, 0.4 + 0.1 * count), 2)

    def _score_clarity(self, response: str) -> float:
        """Estimates clarity based on sentence length and formatting."""
        sentences = [s for s in response.split(".") if len(s.strip()) > 0]
        avg_len = sum(len(s.split()) for s in sentences) / max(1, len(sentences))
        clarity = 1.0 if avg_len < 25 else 0.7 if avg_len < 40 else 0.5
        return clarity

    def _score_tone(self, response: str) -> float:
        """Checks for professionalism and neutrality in tone."""
        tone_markers = ["thank", "please", "ensure", "advise", "review"]
        score = 0.4 + 0.1 * sum(k in response.lower() for k in tone_markers)
        return round(min(1.0, score), 2)
