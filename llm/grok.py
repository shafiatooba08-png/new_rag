import os
from dotenv import load_dotenv
from langchain_ollama import OllamaLLM
from langchain_groq import ChatGroq

load_dotenv()

def get_llm():
    # 1. Groq Fallback LLM Setup
    groq_llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
        api_key=os.getenv("GROQ_API_KEY"),
        temperature=0,
        streaming=True
    )
    
    # 2. Ollama Cloudflare Primary LLM Setup
    try:
        ollama_url = os.getenv("OLLAMA_BASE_URL")
        ollama_model = os.getenv("OLLAMA_MODEL", "qwen3:8b")
        
        primary_llm = OllamaLLM(
            base_url=ollama_url,
            model=ollama_model,
            temperature=0
        )
        # Cloudflare fail hone par Groq API auto-trigger ho jaye gi
        return primary_llm.with_fallbacks([groq_llm])
    except Exception as e:
        print(f"Ollama connection failed, defaulting to Groq API: {e}")
        return groq_llm

llm = get_llm()