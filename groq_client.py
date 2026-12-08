
from groq import Groq

from config import (
    GROQ_API_KEY,
    SMALL_MODEL,
    LARGE_MODEL
)

# Initialize Groq client
client = Groq(api_key=GROQ_API_KEY)


def call_groq(model_type, prompt):
    """
    Call the selected Groq model.

    small = Faster, lower-cost model
    large = More capable escalation model
    """

    if model_type == "small":
        model = SMALL_MODEL

    elif model_type == "large":
        model = LARGE_MODEL

    else:
        raise ValueError(
            "Model type must be 'small' or 'large'."
        )

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=1200,
            temperature=0
        )

        answer = response.choices[0].message.content

        usage = response.usage

        return {
            "text": answer or "",
            "input_tokens": usage.prompt_tokens,
            "output_tokens": usage.completion_tokens,
            "model": model
        }

    except Exception as error:
        raise RuntimeError(
            f"Groq API call failed: {error}"
        ) from error
