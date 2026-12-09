
# core/cost_calculator.py

# Groq standard API pricing in USD per 1 million tokens
MODEL_PRICING = {
    "openai/gpt-oss-20b": {
        "input": 0.075,
        "output": 0.30
    },

    "openai/gpt-oss-120b": {
        "input": 0.15,
        "output": 0.60
    }
}


def calculate_api_cost(model, input_tokens, output_tokens):

    if model not in MODEL_PRICING:
        raise ValueError(f"Pricing not configured for model: {model}")

    prices = MODEL_PRICING[model]

    input_cost = (input_tokens / 1_000_000) * prices["input"]

    output_cost = (output_tokens / 1_000_000) * prices["output"]

    total_cost = input_cost + output_cost

    return {
        "input_cost": input_cost,
        "output_cost": output_cost,
        "total_cost": total_cost
    }


def calculate_estimated_savings(
    input_tokens,
    output_tokens,
    actual_cost,
    baseline_model="openai/gpt-oss-120b"
):
    """
    Compare actual router spending against using the
    expensive model once for the original request.
    """

    baseline = calculate_api_cost(
        baseline_model,
        input_tokens,
        output_tokens
    )

    baseline_cost = baseline["total_cost"]

    savings = baseline_cost - actual_cost

    savings_percentage = (
        (savings / baseline_cost) * 100
        if baseline_cost > 0 else 0
    )

    return {
        "baseline_cost": baseline_cost,
        "actual_cost": actual_cost,
        "savings": savings,
        "savings_percentage": savings_percentage
    }

def calculate_request_cost(api_calls):
    """
    Calculate the total cost of all model calls
    made for one user request.
    """

    total_cost = 0.0

    for call in api_calls:

        result = calculate_api_cost(
            model=call["model"],
            input_tokens=call["input_tokens"],
            output_tokens=call["output_tokens"]
        )

        total_cost += result["total_cost"]

    return total_cost
