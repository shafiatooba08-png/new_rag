import os
from dotenv import load_dotenv
load_dotenv()

from llm.grok import llm
from vectorstore.chroma_store import ChromaStore
from retriever.pipeline import RetrievalPipeline
from retriever.rag_fusion import generate_query_variants


CANDIDATE_QUERIES = [
    "Can I get money instead of unused vacation days when I resign?",
    "Will the company pay if my child has to be admitted to a hospital?",
    "How much advance notice do I have to give before I can quit my job?",
    "What happens if I get into a fight with a colleague at work?",
    "Does my salary increase automatically every year or do I need to ask for it?",
]


def key(doc):
    return doc.page_content[:200]


def show(label, docs, n=5):
    print(f"\n  --- {label} ({len(docs)} docs) ---")
    for i, doc in enumerate(docs[:n], 1):
        category = doc.metadata.get("category", "MISSING")
        preview = doc.page_content[:150].replace("\n", " ")
        print(f"    [{i}] category={category} | {preview!r}")


def diff(label_a, docs_a, label_b, docs_b):
    keys_a = {key(d) for d in docs_a}
    only_in_b = [d for d in docs_b if key(d) not in keys_a]
    if only_in_b:
        print(f"\n  >>> {label_b} found that {label_a} MISSED:")
        for d in only_in_b:
            preview = d.page_content[:150].replace("\n", " ")
            print(f"      + category={d.metadata.get('category','MISSING')} | {preview!r}")
    else:
        print(f"\n  >>> {label_b} found NOTHING new vs {label_a}")


def trace_query(pipeline, query, plain_retriever):
    print("\n" + "=" * 90)
    print(f"QUERY: {query!r}")
    print("=" * 90)

    variants = generate_query_variants(llm, query, n=3)
    print(f"\n  --- Generated query variants ---")
    for v in variants:
        print(f"    - {v!r}")

    plain_docs = plain_retriever.invoke(query)
    show("PLAIN dense similarity search (baseline)", plain_docs)

    fusion_docs = pipeline.rag_fusion_retriever.invoke(query)
    show("RAG FUSION (multi-query + RRF merge)", fusion_docs)

    diff("PLAIN search", plain_docs, "RAG FUSION", fusion_docs)


def main():
    store = ChromaStore()
    pipeline = RetrievalPipeline(llm, store, k=5, final_k=4)

    plain_retriever = store.vector_store.as_retriever(search_kwargs={"k": 5})

    for query in CANDIDATE_QUERIES:
        trace_query(pipeline, query, plain_retriever)


if __name__ == "__main__":
    main()