
import anthropic
import json
import re

from config import (
    ANTHROPIC_API_KEY,
    HAIKU_MODEL,
    SONNET_MODEL
)

# Initialize Anthropic client
client = anthropic.Anthropic(
    api_key=ANTHROPIC_API_KEY
)


def extract_json(text):
    """
    Extract JSON data from Claude's response.
    """

    text = text.strip()

    # Try direct JSON parsing
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Find JSON inside additional text or code blocks
    match = re.search(
        r"\{.*\}",
        text,
        re.DOTALL
    )

    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    raise ValueError(
        "Invalid JSON response from Claude"
    )


def call_claude(model_type, prompt):
    """
    Call Claude Haiku or Claude Sonnet.

    model_type:
        haiku  -> Low-cost model
        sonnet -> More capable model
    """

    # Select model
    if model_type == "haiku":
        model = HAIKU_MODEL

    elif model_type == "sonnet":
        model = SONNET_MODEL

    else:
        raise ValueError(
            "Unsupported model type. Use 'haiku' or 'sonnet'."
        )

    try:
        # Send request to Claude API
        response = client.messages.create(
            model=model,
            max_tokens=1200,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        # Extract text response
        response_text = "".join(
            block.text
            for block in response.content
            if block.type == "text"
        )

        # Return response and token information
        return {
            "text": response_text,
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "model": model
        }

    except anthropic.APIConnectionError as error:
        raise RuntimeError(
            f"Could not connect to Anthropic API: {error}"
        ) from error

    except anthropic.APIStatusError as error:
        raise RuntimeError(
            f"Anthropic API error ({error.status_code}): {error.message}"
        ) from error
