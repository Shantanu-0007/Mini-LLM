"""One OpenAI-compatible client that works with several FREE providers.
Free-tier limits and model names change often - if something 404s, check the
provider's model list and set MODEL in .env."""
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))
load_dotenv()

PROVIDERS = {
    #  name        base_url                                                    key env var          default model
    "groq":       ("https://api.groq.com/openai/v1",                          "GROQ_API_KEY",       "llama-3.3-70b-versatile"),
    "gemini":     ("https://generativelanguage.googleapis.com/v1beta/openai/", "GEMINI_API_KEY",     "gemini-2.5-flash"),
    "openrouter": ("https://openrouter.ai/api/v1",                            "OPENROUTER_API_KEY", "meta-llama/llama-3.3-70b-instruct:free"),
}

PROVIDER = os.getenv("PROVIDER", "groq").lower()
if PROVIDER not in PROVIDERS:
    sys.exit(f"PROVIDER must be one of {list(PROVIDERS)}")
BASE_URL, KEY_VAR, DEFAULT_MODEL = PROVIDERS[PROVIDER]
API_KEY = os.getenv(KEY_VAR)
if not API_KEY:
    sys.exit(f"Missing {KEY_VAR}. Copy .env.example to .env and paste your free key.")

MODEL = os.getenv("MODEL") or DEFAULT_MODEL
client = OpenAI(base_url=BASE_URL, api_key=API_KEY)
print(f"[using {PROVIDER} / {MODEL}]\n")
