# Multi-Agent RAG System

A sophisticated multi-agent Retrieval-Augmented Generation (RAG) system that routes queries to specialized domain agents (HR, Finance, and Technical Support) using keyword-based classification. Each agent uses FAISS vector stores and LangChain to provide context-aware responses from domain-specific documentation.

## Project Description

This system implements a multi-agent architecture where an orchestrator intelligently routes user queries to specialized RAG agents:

- **HR Agent**: Handles questions about payroll, benefits, policies, onboarding, and time tracking
- **Finance Agent**: Manages queries about invoices, reimbursements, expense policies, and financial procedures
- **Tech Agent**: Provides technical support for server issues, deployments, troubleshooting, and IT-related questions

Each agent maintains its own vector store (FAISS) built from domain-specific documents, enabling precise retrieval and context-aware responses. The system integrates with Langfuse for observability and evaluation tracking.

## Setup Instructions

### Prerequisites

- Python 3.8 or higher
- pip package manager

### 1. Install Dependencies

Create a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

Install required packages:

```bash
pip install -r requirements.txt
```

### 2. Set API Keys

Create a `.env` file in the project root directory with the following environment variables:

```bash
# OpenAI API Key (required for LLM)
OPENAI_API_KEY=your_openai_api_key_here

# HuggingFace Embedding Model
RAG_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2

# OpenAI LLM Model
RAG_LLM_MODEL=gpt-5-nano

# Langfuse Configuration (optional, for observability)
LANGFUSE_PUBLIC_KEY=your_langfuse_public_key
LANGFUSE_SECRET_KEY=your_langfuse_secret_key
LANGFUSE_BASE_URL=https://cloud.langfuse.com  # Optional, defaults to cloud
```

**Required API Keys:**
- `OPENAI_API_KEY`: Required for the LLM to generate responses. Get your key from [OpenAI Platform](https://platform.openai.com/api-keys)

**Optional Configuration:**
- `RAG_EMBEDDING_MODEL`: HuggingFace model for embeddings (default: `sentence-transformers/all-MiniLM-L6-v2`)
- `RAG_LLM_MODEL`: OpenAI model for chat completion (default: `gpt-5-nano`)
- Langfuse keys: Only needed if you want to track queries and evaluations in Langfuse

### 3. Verify Data and Indexes

The system expects:
- Document data in `data/` directory:
  - `data/hr_docs/` - HR-related documents
  - `data/finance_docs/` - Finance-related documents
  - `data/tech_docs/` - Technical documentation
- Pre-built indexes in `indexes/` directory (will be created automatically on first run if they don't exist)

## How to Run

### Running as Python Scripts

#### Basic Usage - Multi-Agent System

Run the main orchestrator with example queries:

```bash
cd src
python multi_agent_system.py
```

This will process several example queries and route them to the appropriate agents.

#### Running the Evaluator Demo

Test the evaluation system:

```bash
cd src
python evaluator_demo.py
```

### Running in a Jupyter Notebook

If you prefer to use a Jupyter notebook for interactive exploration:

1. **Install Jupyter** (if not already installed):
   ```bash
   pip install jupyter
   ```

2. **Create a new notebook** or use an existing one in the `src/` directory

3. **Cell Execution Order**:

   **Cell 1: Import and Setup**
   ```python
   import sys
   sys.path.append('.')
   from agents.orchestrator import Orchestrator
   from agents.evaluator import EvaluatorAgent
   from dotenv import load_dotenv
   load_dotenv()
   ```

   **Cell 2: Initialize Orchestrator**
   ```python
   orch = Orchestrator()
   ```

   **Cell 3: Test Query Routing**
   ```python
   query = "How do I update my direct deposit for payroll?"
   result = orch.route(query)
   print(f"Intent: {result['intent']}")
   print(f"Answer: {result['answer']}")
   ```

   **Cell 4: Batch Processing**
   ```python
   queries = [
       "How do I update my direct deposit for payroll?",
       "Our web server returns a 502 after the deploy, how to troubleshoot?",
       "What is the approval workflow for expense reimbursements?",
   ]
   
   for q in queries:
       result = orch.route(q)
       print(f"\nQ: {q}")
       print(f"Routed to: {result['intent']}")
       print(f"Answer: {result['answer'][:200]}...")
   ```

   **Cell 5: Evaluation (Optional)**
   ```python
   evaluator = EvaluatorAgent()
   
   query = "How can I request parental leave?"
   model_response = result['answer']  # Use a previous response
   expected_answer = "Employees request parental leave through the HR portal's 'Leave Management' form."
   
   eval_result = evaluator.evaluate(query, model_response, expected_answer)
   print("Evaluation Scores:", eval_result['scores'])
   ```

## Usage Examples

### Example 1: Single Query Routing

```python
from agents.orchestrator import Orchestrator

orch = Orchestrator()
result = orch.route("How do I update my direct deposit for payroll?")
print(f"Routed to: {result['intent']}")  # Output: Routed to: hr
print(f"Answer: {result['answer']}")
```

### Example 2: Testing Multiple Domains

```python
queries = [
    "How do I update my direct deposit for payroll?",  # HR
    "Our web server returns a 502 after the deploy, how to troubleshoot?",  # Tech
    "What is the approval workflow for expense reimbursements?",  # Finance
]

for query in queries:
    result = orch.route(query)
    print(f"\nQuery: {query}")
    print(f"Intent: {result['intent']}")
    print(f"Answer: {result['answer'][:150]}...")
```

### Example 3: Using Individual Agents Directly

```python
from agents.hr_agent import HRAgent
from agents.tech_agent import TechAgent
from agents.finance_agent import FinanceAgent

# Initialize a specific agent
hr_agent = HRAgent()
hr_agent.build()  # Build the vector store if not already built

# Query directly
response = hr_agent.run("What are the vacation day policies?")
print(response)
```

### Example 4: Response Evaluation

```python
from agents.evaluator import EvaluatorAgent

evaluator = EvaluatorAgent()

query = "How can I request parental leave?"
model_response = "To request parental leave, submit the HR form on the intranet under 'Leave Management'."
expected_answer = "Employees request parental leave through the HR portal's 'Leave Management' form."

result = evaluator.evaluate(query, model_response, expected_answer)
print("Evaluation Metrics:")
for metric, score in result['scores'].items():
    print(f"  {metric}: {score}")
```

### Example 5: Loading Test Queries from JSON

```python
import json
from agents.orchestrator import Orchestrator

orch = Orchestrator()

with open('../test_queries.json', 'r') as f:
    test_data = json.load(f)

for test in test_data['tests']:
    result = orch.route(test['q'])
    print(f"\nQuery: {test['q']}")
    print(f"Expected Intent: {test['intent']}")
    print(f"Actual Intent: {result['intent']}")
    print(f"Match: {'✓' if result['intent'] == test['intent'] else '✗'}")
```

## Configuration Notes

### Vector Store Configuration

- **Index Persistence**: By default, agents persist their FAISS indexes to disk in the `indexes/` directory. This allows faster subsequent runs without rebuilding indexes.
- **Index Paths**: 
  - HR Agent: `indexes/hr_index/`
  - Finance Agent: `indexes/finance_index/`
  - Tech Agent: `indexes/tech_index/`
- **Rebuilding Indexes**: To rebuild an index, delete the corresponding directory in `indexes/` and the agent will recreate it on the next run.

### Retrieval Configuration

- **Top-K Retrieval**: Each agent retrieves the top 4 most relevant documents by default (`k=4`). This can be adjusted in the agent initialization:
  ```python
  hr_agent = HRAgent(k=6)  # Retrieve top 6 documents
  ```

### Classification Configuration

The orchestrator uses a keyword-based classifier by default. You can provide a custom classifier function:

```python
def custom_classifier(query: str) -> str:
    # Your custom logic here
    if "urgent" in query.lower():
        return "hr"  # Route urgent queries to HR
    # ... more logic
    return "finance"  # Default

orch = Orchestrator(classifier=custom_classifier)
```

### Model Configuration

- **Embedding Model**: The default embedding model is `sentence-transformers/all-MiniLM-L6-v2`. You can change this via the `RAG_EMBEDDING_MODEL` environment variable.
- **LLM Model**: The default LLM is `gpt-3.5-turbo`. You can use `gpt-4` or other OpenAI models via the `RAG_LLM_MODEL` environment variable.
- **Temperature**: The LLM temperature is set to 0 for deterministic responses. This can be modified in `base_agent.py`.

### Langfuse Integration

- **Observability**: All queries and agent responses are automatically tracked in Langfuse if credentials are configured.
- **Evaluation Tracking**: The evaluator agent submits scores to Langfuse for monitoring response quality over time.
- **Disabling Langfuse**: If Langfuse keys are not provided, the system will still function but won't track observability data.

## Known Limitations

1. **Keyword-Based Classification**: The default orchestrator uses simple keyword matching for routing queries. This can misclassify ambiguous queries or queries that don't contain expected keywords. For production use, consider implementing a more sophisticated classifier (e.g., using an LLM-based classifier or a trained model).

2. **No Query History**: The system does not maintain conversation history. Each query is processed independently without context from previous interactions.

3. **Fixed Document Sources**: Documents must be placed in the predefined directory structure (`data/hr_docs/`, `data/finance_docs/`, `data/tech_docs/`). The system doesn't support dynamic document addition without rebuilding indexes.

4. **Evaluation Metrics**: The evaluator uses heuristic-based scoring (string overlap, keyword matching) rather than semantic similarity or LLM-based evaluation. This may not accurately reflect response quality for all queries.

5. **Error Handling**: Limited error handling for edge cases such as:
   - Empty document directories
   - Corrupted index files
   - API rate limits or failures
   - Network connectivity issues

6. **Single Language Support**: The system is designed for English-language documents and queries. Performance may degrade with other languages.

7. **No Authentication/Authorization**: The system has no built-in security features. In production, add appropriate authentication and access controls.

8. **Memory Usage**: Loading multiple agents and their vector stores simultaneously can consume significant memory, especially with large document collections.

9. **Synchronous Processing**: All queries are processed synchronously. For high-throughput scenarios, consider implementing asynchronous processing or a queue system.

10. **Limited Customization**: Agent prompts are hardcoded in each agent class. To customize agent behavior, you'll need to modify the source code directly.

## Troubleshooting

### Common Issues

**Issue**: `ModuleNotFoundError` when running scripts
- **Solution**: Ensure you're running from the `src/` directory or have added it to your Python path.

**Issue**: `OPENAI_API_KEY not found`
- **Solution**: Verify your `.env` file is in the project root and contains `OPENAI_API_KEY=your_key_here`.

**Issue**: Index files not found or corrupted
- **Solution**: Delete the `indexes/` directory and let the system rebuild indexes on the next run.

**Issue**: Empty responses or poor quality answers
- **Solution**: 
  - Verify documents exist in the appropriate `data/` subdirectories
  - Check that the embedding model is compatible with your documents
  - Consider increasing the `k` parameter for more context retrieval

## License

See LICENSE file for details.