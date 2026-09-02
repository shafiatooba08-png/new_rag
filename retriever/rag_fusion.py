from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


multi_query_prompt = ChatPromptTemplate.from_template(
"""
You are a NextBridge company assistant helping to improve document search.

Generate {n} different versions of the question below. Each version should
rephrase the question using different wording or focus on a different angle,
so that together they are more likely to match relevant document chunks.

Rules:

1. Return ONLY the questions, one per line.
2. Do not number them, do not add explanations.
3. Keep each variant a single, clear question.

Original question:

{question}

Question variants:
"""
)


def generate_query_variants(llm, question: str, n: int = 3):
    messages = multi_query_prompt.format_messages(question=question, n=n)
    response = llm.invoke(messages)
    lines = [line.strip("-• \t") for line in response.content.strip().split("\n")]
    variants = [line for line in lines if line]
    return variants[:n]


def reciprocal_rank_fusion(ranked_lists, k=60):
    """
    ranked_lists: list of lists of Documents, each already ranked best-first.
    k: RRF constant (60 is the standard default from the original paper).

    Returns docs sorted by fused RRF score, highest first.
    """
    scores = {}
    doc_lookup = {}

    for docs in ranked_lists:
        for rank, doc in enumerate(docs):
            key = doc.page_content[:200]
            doc_lookup[key] = doc
            scores[key] = scores.get(key, 0) + 1.0 / (k + rank + 1)

    ranked_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)
    return [doc_lookup[key] for key in ranked_keys], scores


def build_rag_fusion_retriever(llm, chroma_store, k=5, n_variants=3):
    """
    Returns a LangChain Runnable: query (str) -> list[Document]

    Generates n_variants rephrasings of the query, retrieves top-k for each
    via plain dense similarity search, then merges all ranked lists using
    Reciprocal Rank Fusion (RRF).
    """
    vector_store = chroma_store.vector_store

    def retrieve(query: str):
        print(f"\n[RAG FUSION] Triggered for query: {query!r}")
        variants = generate_query_variants(llm, query, n=n_variants)
        print(f"[RAG FUSION] Generated {len(variants)} variants: {variants}")
        all_queries = [query] + variants  # include original too

        ranked_lists = [
            vector_store.similarity_search(q, k=k) for q in all_queries
        ]

        fused_docs, _ = reciprocal_rank_fusion(ranked_lists)
        print(f"[RAG FUSION] Fused into {len(fused_docs)} final docs")
        return fused_docs[:k]

    return RunnableLambda(retrieve)