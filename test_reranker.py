import os
from dotenv import load_dotenv

# Environment variables load karein
load_dotenv()

from llm.grok import llm
from vectorstore.chroma_store import ChromaStore
from retriever.hybrid_retriever import HybridRetriever
from retriever.self_query import build_self_query_retriever
from retriever.reranker import RerankerRetriever

def test_production_pipeline():
    print("=" * 70)
    print("STEP 5: END-TO-END RETRIEVAL PIPELINE TEST")
    print("=" * 70)

    # 1. Store and Base Retrievers Initialization
    store = ChromaStore()
    
    # Self-Query Retriever (Category filter ke liye)
    self_query_retriever = build_self_query_retriever(llm, store, k=10)
    
    # Hybrid Retriever (BM25 + Vector Search)
    hybrid_retriever = HybridRetriever(vector_store=store.vector_store, k=10)
    
    # 2. Final Reranker Pipeline (FlashRank/Cohere Reranker top 4 chunks ke liye)
    # Target top 4 relevant chunks after reranking
    production_pipeline = RerankerRetriever(
        base_retriever=hybrid_retriever,
        top_n=4
    )

    test_queries = [
        "provident fund withdrawal process",
        "list of panel hospitals in Lahore",
        "OPD claim form submission rules",
        "harassment policy complaint procedure",
        "discount at diagnostic centres"
    ]

    for query in test_queries:
        print(f"\n----------------------------------------------------------------------")
        print(f"QUERY: '{query}'")
        print(f"----------------------------------------------------------------------")

        try:
            # End-to-End retrieval execution
            docs = production_pipeline.invoke(query)
            
            if not docs:
                print("❌ No documents returned!")
            else:
                print(f"✅ Returned {len(docs)} Top Reranked Chunks:\n")
                for idx, doc in enumerate(docs, 1):
                    category = doc.metadata.get("category", "UNKNOWN")
                    source = doc.metadata.get("source", "UNKNOWN")
                    score = doc.metadata.get("relevance_score", "N/A")
                    preview = doc.page_content.replace("\n", " ")[:140]
                    
                    print(f"  [{idx}] Category: {category:<18} | Score: {score}")
                    print(f"      Source  : {source}")
                    print(f"      Preview : '{preview}...'\n")
                    
        except Exception as e:
            print(f"❌ Failed for query '{query}': {e}")

    print("=" * 70)
    print("STEP 5 COMPLETE — Review top 4 reranked chunks for accuracy.")
    print("=" * 70)

if __name__ == "__main__":
    test_production_pipeline()