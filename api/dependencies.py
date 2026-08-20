from vectorstore.chroma_store import ChromaStore
from llm.grok import llm
from rag.graph import build_rag_graph, build_prep_graph
from memory.storage import MemoryStorage
from rag.search.web_search import WebSearch
from retriever.pipeline import RetrievalPipeline

store = ChromaStore()
web_search = WebSearch()
pipeline = RetrievalPipeline(llm, store)

memory = MemoryStorage()

pending_emails = {}

rag_graph = build_rag_graph(llm, pipeline, memory, web_search, pending_emails)
prep_graph = build_prep_graph(llm, pipeline, memory, web_search, pending_emails)