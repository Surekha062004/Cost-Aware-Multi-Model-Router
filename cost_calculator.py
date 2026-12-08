
from config import MODEL_PRICING


def calculate_cost(model_type, input_tokens, output_tokens):
    """
    Calculate API cost in USD.
    Pricing is per 1 million tokens.
    """

    pricing = MODEL_PRICING[model_type]

    input_cost = (
        input_tokens * pricing["input"]
    ) / 1_000_000

    output_cost = (
        output_tokens * pricing["output"]
    ) / 1_000_000

    return round(input_cost + output_cost, 8)


def calculate_savings(actual_cost, baseline_cost):
    """
    Positive = savings.
    Negative = router cost more than baseline.
    """

    return round(baseline_cost - actual_cost, 8)
