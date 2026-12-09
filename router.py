
import json
import re

from config import CONFIDENCE_THRESHOLD
from groq_client import call_groq
from cost_calculator import calculate_cost, calculate_savings


# --------------------------------------------------
# 1. Detect complex requests
# --------------------------------------------------

def detect_complexity(user_input):

    complexity_keywords = [
        "compare",
        "analyse",
        "analyze",
        "evaluate",
        "architecture",
        "multiple steps",
        "in-depth",
        "comprehensive",
        "detailed analysis",
        "reason step by step",
        "complex"
    ]

    text = user_input.lower()

    flags = [
        word for word in complexity_keywords
        if word in text
    ]

    if len(user_input.split()) > 180:
        flags.append("long input")

    return len(flags) > 0, flags


# --------------------------------------------------
# 2. Build task-specific prompt
# --------------------------------------------------

def build_prompt(task_type, user_input):

    instructions = {
        "Classification": (
            "Classify the input into the most suitable category. "
            "For sentiment classification, identify positive, "
            "negative, or neutral."
        ),

        "Extraction": (
            "Extract the important entities and information "
            "from the input."
        ),

        "Summarisation": (
            "Create a clear and concise summary of the input."
        ),

        "Q&A": (
            "Answer the user's question accurately and clearly."
        )
    }

    task_instruction = instructions.get(
        task_type,
        "Complete the requested task accurately."
    )

    return f"""
You are an AI assistant performing a {task_type} task.

TASK INSTRUCTION:
{task_instruction}

USER INPUT:
{user_input}

Return ONLY valid JSON in this format:

{{
    "answer": "Your completed answer",
    "confidence": 0.95,
    "reason": "Explain briefly why you are confident"
}}

Rules:
1. Confidence must be a number between 0 and 1.
2. Do not include Markdown code fences.
3. Do not write anything outside the JSON.
"""


# --------------------------------------------------
# 3. Extract JSON from model response
# --------------------------------------------------

def extract_json(text):

    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(
        r"\{.*\}",
        text,
        re.DOTALL
    )

    if match:
        return json.loads(match.group())

    raise ValueError("Could not extract valid JSON")


# --------------------------------------------------
# 4. Parse model response
# --------------------------------------------------

def parse_model_response(response):

    raw_text = response["text"]

    try:
        data = extract_json(raw_text)

        answer = str(data["answer"])

        confidence = float(data["confidence"])

        if not 0 <= confidence <= 1:
            raise ValueError("Confidence must be between 0 and 1")

        reason = str(data.get("reason", ""))

        return answer, confidence, reason

    except (ValueError, TypeError, KeyError, json.JSONDecodeError):
        return raw_text, 0.0, "Invalid or malformed JSON response"


# --------------------------------------------------
# 5. Main routing function
# --------------------------------------------------

def process_task(task_type, user_input):

    if not user_input or not user_input.strip():
        raise ValueError("Please enter some input.")

    valid_types = [
        "Classification",
        "Extraction",
        "Summarisation",
        "Q&A"
    ]

    if task_type not in valid_types:
        raise ValueError(
            f"Task type must be one of: {valid_types}"
        )

    prompt = build_prompt(task_type, user_input)

    is_complex, complexity_flags = detect_complexity(
        user_input
    )

    # ----------------------------------------------
    # First attempt: Small model
    # ----------------------------------------------

    first_response = call_groq(
        "small",
        prompt
    )

    first_answer, first_confidence, first_reason = (
        parse_model_response(first_response)
    )

    small_cost = calculate_cost(
        "small",
        first_response["input_tokens"],
        first_response["output_tokens"]
    )

    # ----------------------------------------------
    # Decide whether escalation is required
    # ----------------------------------------------

    escalation_reasons = []

    if first_confidence < CONFIDENCE_THRESHOLD:
        escalation_reasons.append("Low confidence")

    if is_complex:
        escalation_reasons.append(
            "Complex request: " + ", ".join(complexity_flags)
        )

    escalated = len(escalation_reasons) > 0

    # ----------------------------------------------
    # Accept small model response
    # ----------------------------------------------

    if not escalated:

        actual_cost = small_cost

        # Estimated large-model-only baseline using
        # the same token counts as the small-model call.
        baseline_cost = calculate_cost(
            "large",
            first_response["input_tokens"],
            first_response["output_tokens"]
        )

        return {
            "task_type": task_type,
            "answer": first_answer,
            "model_used": first_response["model"],
            "model_tier": "small",
            "confidence": first_confidence,
            "reason": first_reason,
            "escalated": False,
            "escalation_reason": "",
            "input_tokens": first_response["input_tokens"],
            "output_tokens": first_response["output_tokens"],
            "actual_cost": actual_cost,
            "baseline_cost": baseline_cost,
            "savings": calculate_savings(
                actual_cost,
                baseline_cost
            )
        }

    # ----------------------------------------------
    # Second attempt: Large model
    # ----------------------------------------------

    second_response = call_groq(
        "large",
        prompt
    )

    second_answer, second_confidence, second_reason = (
        parse_model_response(second_response)
    )

    large_cost = calculate_cost(
        "large",
        second_response["input_tokens"],
        second_response["output_tokens"]
    )

    # Both API calls contribute to actual cost
    actual_cost = small_cost + large_cost

    # Baseline: large model alone on this same prompt
    baseline_cost = large_cost

    total_input_tokens = (
        first_response["input_tokens"]
        + second_response["input_tokens"]
    )

    total_output_tokens = (
        first_response["output_tokens"]
        + second_response["output_tokens"]
    )

    return {
        "task_type": task_type,
        "answer": second_answer,
        "model_used": second_response["model"],
        "model_tier": "large",
        "confidence": second_confidence,
        "reason": second_reason,
        "escalated": True,
        "escalation_reason": "; ".join(escalation_reasons),
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "actual_cost": actual_cost,
        "baseline_cost": baseline_cost,
        "savings": calculate_savings(
            actual_cost,
            baseline_cost
        )
    }

