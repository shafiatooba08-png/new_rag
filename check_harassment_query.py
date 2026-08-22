import os
from dotenv import load_dotenv
load_dotenv()

from llm.grok import llm
from vectorstore.chroma_store import ChromaStore
from retriever.pipeline import RetrievalPipeline


def main():
    store = ChromaStore()
    pipeline = RetrievalPipeline(llm, store, k=5, final_k=4)

    query = "What happens if I get into a fight with a colleague at work?"

    hybrid_raw = pipeline.hybrid_retriever.invoke(query)
    hyde_raw = pipeline.hyde_retriever.invoke(query)

    print("HYBRID all results:")
    for d in hybrid_raw:
        print(" -", d.metadata.get("category"), "|", d.page_content[:100].replace("\n", " "))

    print("\nHYDE all results:")
    for d in hyde_raw:
        print(" -", d.metadata.get("category"), "|", d.page_content[:100].replace("\n", " "))


if __name__ == "__main__":
    main()