"""
Demo script for the CRAG (Corrective RAG) loop.

Isko chalane se pehle confirm kar lo:
- .env mein OLLAMA_BASE_URL aur TAVILY_API_KEY set hain
- ingestion.py already chal chuka hai (Chroma DB mein data hai)

Run:
    python test_crag_demo.py
"""

from vectorstore.chroma_store import ChromaStore
from retriever.pipeline import RetrievalPipeline
from llm.grok import llm
from memory.storage import MemoryStorage
from rag.search.web_search import WebSearch
from rag.agentic_graph import build_crag_graph


def print_state_history(graph, config):
    print("\n" + "=" * 60)
    print("STATE HISTORY (oldest -> newest)")
    print("=" * 60)

    history = list(graph.get_state_history(config))
    history.reverse()  # get_state_history comes back newest-first

    for i, snapshot in enumerate(history, start=1):
        values = snapshot.values
        print(f"\nStep {i}")
        print(f"  next node(s)   : {snapshot.next}")
        print(f"  search_question: {values.get('search_question')}")
        print(f"  grade          : {values.get('grade')}")
        print(f"  retry_count    : {values.get('retry_count')}")
        if values.get("answer"):
            print(f"  answer         : {values.get('answer')[:200]}")

    print("\n" + "=" * 60)


def run_query(graph, question: str, session_id: str):
    config = {"configurable": {"thread_id": session_id}}

    print(f"\n\n########## QUESTION: {question} ##########")

    result = graph.invoke(
        {"question": question, "session_id": session_id},
        config=config,
    )

    print("\nFINAL ANSWER:")
    print(result.get("answer"))

    print_state_history(graph, config)


if __name__ == "__main__":
    store = ChromaStore()
    web_search = WebSearch()
    pipeline = RetrievalPipeline(llm, store)
    memory = MemoryStorage()
    pending_emails = {}

    crag_graph = build_crag_graph(llm, pipeline, memory, web_search, pending_emails, max_retries=2)

    # 1) Ek query jo pehli baar mein hi acchi tarah retrieve ho jani chahiye
    #    (isse dekhna hai ke grade turant "sufficient" aata hai, loop nahi chalta)
    run_query(crag_graph, "What is NextBridge's leave policy?", session_id="demo-easy")

    # 2) Ek query jo jaanbujh kar vague/off-target hai, taake pehli retrieval
    #    weak/irrelevant documents laaye aur corrective loop trigger ho.
    #    Yeh query badal do agar tumhare documents ke content ke hisaab se
    #    koi behtar "bad first-pass" example ban sake.
    run_query(
        crag_graph,
        "If I withdraw my entire provident fund, can I later take a PF loan again?",
        session_id="demo-hard",
    )