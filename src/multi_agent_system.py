from agents.orchestrator import Orchestrator

# Example usage
if __name__ == "__main__":
    orch = Orchestrator()
    examples = [
        "How do I update my direct deposit for payroll?",
        "Our web server returns a 502 after the deploy, how to troubleshoot?",
        "What is the approval workflow for expense reimbursements?",
        "I need to reset my password on the internal VPN",
    ]
    for q in examples:
        out = orch.route(q)
        print("Q:", q)
        print("Routed to:", out["intent"])
        print("Answer (truncated):", out["answer"][:400] if isinstance(out["answer"], str) else out["answer"])
        print("---")
