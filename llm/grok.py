import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama

load_dotenv()


def get_llm():

    ollama_url = os.getenv("OLLAMA_BASE_URL")
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:8b")

    if not ollama_url:
        raise ValueError("OLLAMA_BASE_URL is not configured")

    return ChatOllama(
        base_url=ollama_url,
        model=ollama_model,
        temperature=0,
    )


llm = get_llm()