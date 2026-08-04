from vectorstore.chroma_store import ChromaStore
from llm.grok import llm
from rag.chain import RAGChain
from memory.storage import MemoryStorage
from rag.search.web_search import WebSearch

store = ChromaStore()
web_search = WebSearch()
retriever = store.as_retriever()


memory = MemoryStorage()


rag = RAGChain(
    llm,
    retriever,
    memory,
    web_search
)