import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Import the fallback-enabled LLM from your grok.py
from llm.grok import llm
from vectorstore.chroma_store import ChromaStore
from retriever.self_query import build_self_query_retriever

def test_self_query():
    print("=" * 70)
    print("SELF-QUERY RETRIEVER TEST")
    print("=" * 70)

    # Initialize components
    store = ChromaStore()
    
    try:
        # Build Self-Query Retriever using our smart LLM
        self_query_retriever = build_self_query_retriever(llm, store, k=5)
    except Exception as e:
        print(f"❌ Failed to initialize SelfQueryRetriever: {e}")
        return

    test_queries = [
        "provident fund withdrawal process",
        "list of panel hospitals",
        "OPD claim form",
        "harassment policy complaint procedure",
        "discount at diagnostic centres",
        "employee handbook leave policy",
        "ISO 9001 quality policy"
    ]

    for query in test_queries:
        print(f"\n----------------------------------------------------------------------")
        print(f"QUERY: '{query}'")
        print(f"----------------------------------------------------------------------")

        try:
            docs = self_query_retriever.invoke(query)
            if not docs:
                print("❌ No documents returned!")
            else:
                for idx, doc in enumerate(docs, 1):
                    category = doc.metadata.get("category", "UNKNOWN")
                    source = doc.metadata.get("source", "UNKNOWN")
                    preview = doc.page_content.replace("\n", " ")[:150]
                    print(f"  [{idx}] category: {category:<20} source: {source}")
                    print(f"      preview: '{preview}...'")
        except Exception as e:
            print(f"❌ Failed: {e}")

    print("\n" + "=" * 70)
    print("DONE — Check if categories match strictly for each query.")
    print("=" * 70)

if __name__ == "__main__":
    test_self_query()