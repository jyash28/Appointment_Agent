from groq import Groq
from langchain_groq import ChatGroq
from dotenv import load_dotenv
import os

# Load environment variables from .env file
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
groq_client = Groq(api_key=GROQ_API_KEY)

llm_for_tools = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)
llm = ChatGroq(model="llama-3.3-70b-versatile", api_key=GROQ_API_KEY)

def ask_groq(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    response = groq_client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=messages,
        temperature=0.1,
        max_tokens=1024,
    )
    return response.choices[0].message.content
