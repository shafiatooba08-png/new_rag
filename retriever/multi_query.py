from langchain_classic.retrievers.multi_query import MultiQueryRetriever


def build_multi_query_retriever(llm, chroma_store, k=5):
    """
    LangChain's built-in multi-query retriever.

    Similar idea to our RAG Fusion: generates multiple rephrasings of the
    query with the LLM, retrieves for each, then returns the UNIQUE UNION
    of all results (no RRF re-ranking, no score weighting — just dedup).
    """
    base_retriever = chroma_store.vector_store.as_retriever(search_kwargs={"k": k})

    return MultiQueryRetriever.from_llm(
        retriever=base_retriever,
        llm=llm,
    )