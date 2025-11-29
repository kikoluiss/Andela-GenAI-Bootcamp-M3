from agents.evaluator import EvaluatorAgent

# Initialize evaluator
evaluator = EvaluatorAgent()

# Simulate evaluation
query = "How can I request parental leave?"
model_response = "To request parental leave, submit the HR form on the intranet under 'Leave Management'."
expected_answer = "Employees request parental leave through the HR portal's 'Leave Management' form."

result = evaluator.evaluate(query, model_response, expected_answer)
print("Evaluation Results:")
print(result)
