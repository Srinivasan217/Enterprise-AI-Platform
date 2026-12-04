
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

api_key = os.getenv("NVIDIA_API_KEY")
model = os.getenv("NVIDIA_MODEL")

if not api_key:
    raise ValueError("NVIDIA_API_KEY is missing.")

url = "https://integrate.api.nvidia.com/v1/chat/completions"

payload = {
    "model": model,
    "messages": [
        {
            "role": "user",
            "content": "Reply with the word READY."
        }
    ],
    "max_tokens": 100,
    "temperature": 0,
    "stream": False,
    "reasoning_budget": 0
}

response = requests.post(
    url,
    headers={
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json"
    },
    json=payload,
    timeout=90
)

print("Model:", model)
print("HTTP Status:", response.status_code)
print("Response:", response.text[:1500])
