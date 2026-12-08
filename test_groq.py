
from groq_client import call_groq

result = call_groq(
    "small",
    "Explain Generative AI in simple words."
)

print("\nMODEL:", result["model"])

print("\nANSWER:")
print(result["text"])

print("\nINPUT TOKENS:", result["input_tokens"])

print("\nOUTPUT TOKENS:", result["output_tokens"])
