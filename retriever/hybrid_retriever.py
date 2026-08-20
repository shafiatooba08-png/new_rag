from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


def load_all_chunks(chroma_store):
    raw = chroma_store.vector_store.get(include=["documents", "metadatas"])

    chunks = [
        Document(page_content=text, metadata=meta)
        for text, meta in zip(raw["documents"], raw["metadatas"])
    ]
    return chunks


def build_hybrid_retriever(chroma_store, k=5):
    all_chunks = load_all_chunks(chroma_store)

    dense_retriever = chroma_store.vector_store.as_retriever(
        search_kwargs={"k": k}
    )

    bm25_retriever = BM25Retriever.from_documents(all_chunks)
    bm25_retriever.k = k

    hybrid = EnsembleRetriever(
        retrievers=[bm25_retriever, dense_retriever],
        weights=[0.4, 0.6]
    )

    return hybrid