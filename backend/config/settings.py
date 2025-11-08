from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
WEAVIATE_URL = os.getenv("WEAVIATE_URL", "http://localhost:8080")

if not GROQ_API_KEY:
    raise ValueError("Missing GROQ_API_KEY in environment variables!")