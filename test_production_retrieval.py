"""
Tests the ACTUAL retrieval logic used in rag/graph.py's retrieve_docs()
function -- not the unused Retriever class, not the unused MMR config in
ChromaStore.as_retriever(). This is the real path:

    docs_with_scores = retriever.vectorstore.similarity_search_with_score(query, k=5)
    documents = [doc for doc, score in docs_with_scores if score < 0.5]

IMPORTANT: similarity_search_with_score returns a DISTANCE score, not a
relevance/similarity score. For Chroma, LOWER = MORE similar (opposite of
the relevance scores we tested before, where higher = more similar).
So "score < 0.5" is meant to keep only close/similar matches.

Run from project root: python test_production_retrieval.py
"""

from vectorstore.chroma_store import ChromaStore

SAMPLE_QUERIES = [
    "What is the maternity leave policy?",
    "How many sick leaves are employees entitled to?",
    "What are the eligibility criteria for leave?",
    "Tell me about health insurance benefits.",
    "What is the process for requesting annual leave?",
    "Are there any remote work policies?",
    "What happens if I don't use my leaves?",
    "How is overtime compensated?",
    "What is the notice period for resignation?",
    "What benefits are available after probation?",
]

CURRENT_THRESHOLD = 0.5   # exactly what graph.py uses: score < 0.5
RAW_TOP_K = 10            # pull more than production's k=5 so we can see
                           # what's being missed just past the cutoff


def main():
    store = ChromaStore()
    vectorstore = store.vector_store  # same object graph.py reaches via retriever.vectorstore

    for query in SAMPLE_QUERIES:
        print("=" * 80)
        print(f"QUERY: {query}")
        print("-" * 80)

        # This is the SAME call graph.py makes, just with a bigger k so we
        # can see the full picture (production uses k=5).
        results = vectorstore.similarity_search_with_score(query, k=RAW_TOP_K)

        if not results:
            print("No results at all from vectorstore for this query.")
            continue

        print(f"Top {len(results)} raw results (DISTANCE score -- lower = more similar):")
        passed, dropped = [], []
        for i, (doc, score) in enumerate(results):
            snippet = doc.page_content[:80].replace("\n", " ")
            # graph.py's actual filter: score < 0.5
            marker = "PASS" if score < CURRENT_THRESHOLD else "DROP"
            (passed if marker == "PASS" else dropped).append((doc, score))
            print(f"  [{i+1}] distance={score:.4f} [{marker}]  {snippet}...")

        # production only ever looks at the first k=5 raw results anyway,
        # then filters those by score < 0.5
        first_5 = results[:5]
        first_5_passed = [d for d, s in first_5 if s < CURRENT_THRESHOLD]

        print(
            f"\n  -> Of the FIRST 5 (what production actually retrieves before filtering): "
            f"{len(first_5_passed)} would PASS score<{CURRENT_THRESHOLD}, "
            f"{5 - len(first_5_passed)} would be DROPPED"
        )
        if len(first_5_passed) == 0:
            print("  -> WARNING: production would retrieve ZERO documents for this query "
                  "and fall through to web search (or 'no_answer').")

    print("=" * 80)
    print("Done. This reflects EXACTLY what rag/graph.py's retrieve_docs() does today.")


if __name__ == "__main__":
    main()