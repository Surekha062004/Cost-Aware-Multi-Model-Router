
from router import process_task

# Test 1: Simple request
print("\n========== SIMPLE REQUEST ==========")

result1 = process_task(
    "Q&A",
    "What is Python? Explain in two sentences."
)

print("Answer:", result1["answer"])
print("Model:", result1["model_used"])
print("Confidence:", result1["confidence"])
print("Escalated:", result1["escalated"])
print("Actual cost:", result1["actual_cost"])


# Test 2: Complex request
print("\n========== COMPLEX REQUEST ==========")

result2 = process_task(
    "Q&A",
    "Compare RAG and fine-tuning in detail. "
    "Analyse their architecture, advantages, disadvantages, "
    "use cases, and explain when to choose each approach."
)

print("Answer:", result2["answer"])
print("Model:", result2["model_used"])
print("Confidence:", result2["confidence"])
print("Escalated:", result2["escalated"])
print("Escalation reason:", result2["escalation_reason"])
print("Actual cost:", result2["actual_cost"])
print("Estimated savings:", result2["savings"])
