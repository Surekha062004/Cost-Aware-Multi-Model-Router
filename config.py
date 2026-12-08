
import os
from dotenv import load_dotenv

load_dotenv()

# Groq API configuration
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Model configuration
SMALL_MODEL = os.getenv(
    "SMALL_MODEL",
    "openai/gpt-oss-20b"
)

LARGE_MODEL = os.getenv(
    "LARGE_MODEL",
    "openai/gpt-oss-120b"
)

# Router confidence threshold
CONFIDENCE_THRESHOLD = float(
    os.getenv("CONFIDENCE_THRESHOLD", "0.75")
)

# n8n webhook
N8N_WEBHOOK_URL = os.getenv("N8N_WEBHOOK_URL", "")

# Pricing per million tokens (USD).
# Update these values using the current Groq pricing page.
MODEL_PRICING = {
    "small": {
        "input": 0.0,
        "output": 0.0
    },
    "large": {
        "input": 0.0,
        "output": 0.0
    }
}

# Validate API key
if not GROQ_API_KEY:
    raise ValueError(
        "GROQ_API_KEY is missing. Please check your .env file."
    )
