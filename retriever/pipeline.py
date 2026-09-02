from retriever.hybrid_retriever import build_hybrid_retriever
from retriever.self_query import build_self_query_retriever
from retriever.hyde import build_hyde_retriever
from retriever.rag_fusion import build_rag_fusion_retriever
from retriever.reranker import rerank
from retriever.multi_query import build_multi_query_retriever


class RetrievalPipeline:

    def __init__(self, llm, chroma_store, k=5, final_k=4):
        self.hybrid_retriever = build_hybrid_retriever(chroma_store, k=k)

        try:
            self.self_query_retriever = build_self_query_retriever(llm, chroma_store, k=k)
        except Exception as e:
            print("Self-query initialization failed, skipping:", e)
            self.self_query_retriever = None

        self.hyde_retriever = build_hyde_retriever(llm, chroma_store, k=k)
        self.rag_fusion_retriever = build_rag_fusion_retriever(llm, chroma_store, k=k, n_variants=3)
        self.multi_query_retriever = build_multi_query_retriever(llm, chroma_store, k=k)

        self.final_k = final_k

    def retrieve(self, query, use_hyde=True, use_rag_fusion=False, use_multi_query=True, use_self_query=False):
        hybrid_docs = self.hybrid_retriever.invoke(query)
        print(f"[TRACE] hybrid_docs: {len(hybrid_docs)} | categories: {[d.metadata.get('category') for d in hybrid_docs]}")

        if use_self_query and self.self_query_retriever is not None:
            try:
                self_query_docs = self.self_query_retriever.invoke(query)
                print(f"[TRACE] self_query_docs: {len(self_query_docs)} | categories: {[d.metadata.get('category') for d in self_query_docs]}")
            except Exception as e:
                print("Self-query failed, skipping:", e)
                self_query_docs = []
        else:
            self_query_docs = []

        if use_hyde:
            try:
                hyde_docs = self.hyde_retriever.invoke(query)
                print(f"[TRACE] hyde_docs: {len(hyde_docs)} | categories: {[d.metadata.get('category') for d in hyde_docs]}")
            except Exception as e:
                print("HyDE failed, skipping:", e)
                hyde_docs = []
        else:
            hyde_docs = []

        if use_rag_fusion:
            try:
                fusion_docs = self.rag_fusion_retriever.invoke(query)
                print(f"[TRACE] fusion_docs: {len(fusion_docs)} | categories: {[d.metadata.get('category') for d in fusion_docs]}")
            except Exception as e:
                print("RAG Fusion failed, skipping:", e)
                fusion_docs = []
        else:
            fusion_docs = []

        if use_multi_query:
            try:
                multi_query_docs = self.multi_query_retriever.invoke(query)
                print(f"[TRACE] multi_query_docs: {len(multi_query_docs)} | categories: {[d.metadata.get('category') for d in multi_query_docs]}")
            except Exception as e:
                print("Multi-query failed, skipping:", e)
                multi_query_docs = []
        else:
            multi_query_docs = []

        combined = hybrid_docs + self_query_docs + hyde_docs + fusion_docs + multi_query_docs

        seen = set()
        unique_docs = []
        for doc in combined:
            key = doc.page_content[:200]
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)

        final_docs = rerank(query, unique_docs, top_n=self.final_k)
        print(f"[TRACE] final after rerank: {len(final_docs)} | categories: {[d.metadata.get('category') for d in final_docs]}")

        return final_docs