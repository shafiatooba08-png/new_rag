from retriever.hybrid_retriever import build_hybrid_retriever
from retriever.self_query import build_self_query_retriever
from retriever.hyde import build_hyde_retriever
from retriever.reranker import rerank


class RetrievalPipeline:

    def __init__(self, llm, chroma_store, k=5, final_k=4):
        self.hybrid_retriever = build_hybrid_retriever(chroma_store, k=k)

        try:
            self.self_query_retriever = build_self_query_retriever(llm, chroma_store, k=k)
        except Exception as e:
            print("Self-query initialization failed, skipping:", e)
            self.self_query_retriever = None

        self.hyde_retriever = build_hyde_retriever(llm, chroma_store, k=k)

        self.final_k = final_k

    def retrieve(self, query, use_hyde=True):
        hybrid_docs = self.hybrid_retriever.invoke(query)

        if self.self_query_retriever is None:
            self_query_docs = []
        else:
            try:
                self_query_docs = self.self_query_retriever.invoke(query)
            except Exception as e:
                print("Self-query failed, skipping:", e)
                self_query_docs = []

        if use_hyde:
            try:
                hyde_docs = self.hyde_retriever.invoke(query)
            except Exception as e:
                print("HyDE failed, skipping:", e)
                hyde_docs = []
        else:
            hyde_docs = []

        combined = hybrid_docs + self_query_docs + hyde_docs

        seen = set()
        unique_docs = []
        for doc in combined:
            key = doc.page_content[:200]
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)

        return rerank(query, unique_docs, top_n=self.final_k)