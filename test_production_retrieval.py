import os
from dotenv import load_dotenv
load_dotenv()

from llm.grok import llm
from vectorstore.chroma_store import ChromaStore
from retriever.pipeline import RetrievalPipeline

def test_production_pipeline():
    store = ChromaStore()
    pipeline = RetrievalPipeline(llm, store, k=10, final_k=4)

    test_queries = [
        "provident fund withdrawal process",
        "list of panel hospitals in Lahore",
        "OPD claim form submission rules",
        "harassment policy complaint procedure",
        "discount at diagnostic centres",
    ]

    for query in test_queries:
        print(f"\nQUERY: {query!r}")
        try:
            docs = pipeline.retrieve(query)
            for i, doc in enumerate(docs, 1):
                print(f"  [{i}] category={doc.metadata.get('category')} preview={doc.page_content[:120]!r}")
        except Exception as e:
            print(f"❌ Failed: {e}")

if __name__ == "__main__":
    test_production_pipeline()