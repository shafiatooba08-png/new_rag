import os
from dotenv import load_dotenv

# Environment variables load karein
load_dotenv()

from llm.grok import llm
from vectorstore.chroma_store import ChromaStore
from retriever.hybrid_retriever import HybridRetriever
from retriever.reranker import RerankerRetriever

def test_production_pipeline():
    print("\n" + "=" * 70)
    print("STEP 5: END-TO-END RETRIEVAL PIPELINE TEST")
    print("=" * 70)

    # 1. Initialize Chroma Store
    store = ChromaStore()
    
    # 2. Base Hybrid Retriever
    hybrid_retriever = HybridRetriever(vector_store=store.vector_store, k=10)
    
    # 3. Final Production Pipeline (Hybrid + Reranker to Top 4)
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
            docs = production_pipeline.invoke(query)
            
            if not docs:
                print("❌ No documents returned!")
            else:
                print(f"✅ Returned {len(docs)} Top Reranked Chunks:\n")
                for idx, doc in enumerate(docs, 1):
                    category = doc.metadata.get("category", "UNKNOWN")
                    source = doc.metadata.get("source", "UNKNOWN")
                    preview = doc.page_content.replace("\n", " ")[:130]
                    
                    print(f"  [{idx}] Category: {category:<18} | Source: {source}")
                    print(f"      Preview : '{preview}...'\n")
                    
        except Exception as e:
            print(f"❌ Failed for query '{query}': {e}")

    print("=" * 70)
    print("STEP 5 COMPLETE — End-to-End Retrieval Pass!")
    print("=" * 70 + "\n")

# YEH LINE BOHOT IMPORTANT HAI (Execution Trigger)
if __name__ == "__main__":
    test_production_pipeline()