from vectorstore.chroma_store import ChromaStore
from llm.grok import llm
from rag.graph import build_rag_graph, build_prep_graph
from memory.storage import MemoryStorage
from rag.search.web_search import WebSearch

store = ChromaStore()
web_search = WebSearch()
retriever = store.as_retriever()

memory = MemoryStorage()

# Shared across both graphs so an email drafted via /stream can be
# confirmed ("yes") through /ask as well, and vice versa.
pending_emails = {}

rag_graph = build_rag_graph(llm, retriever, memory, web_search, pending_emails)
prep_graph = build_prep_graph(llm, retriever, memory, web_search, pending_emails)