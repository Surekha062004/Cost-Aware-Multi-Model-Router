
from database import (
    initialize_database,
    save_request,
    get_history
)

# Create database and table
initialize_database()

# Sample router response
sample_result = {
    "task_type": "Q&A",
    "answer": "Generative AI creates new content.",
    "model_used": "openai/gpt-oss-20b",
    "confidence": 0.95,
    "escalated": False,
    "escalation_reason": "",
    "input_tokens": 50,
    "output_tokens": 30,
    "actual_cost": 0.0,
    "baseline_cost": 0.0,
    "savings": 0.0
}

# Save request
save_request(
    sample_result,
    "Explain Generative AI."
)

# Retrieve request history
history = get_history()

print("\nDATABASE REQUEST HISTORY")
print(history.to_string(index=False))
