import os
from dotenv import load_dotenv
load_dotenv()

from llm.grok import llm
from vectorstore.chroma_store import ChromaStore
from retriever.pipeline import RetrievalPipeline
from retriever.hyde import hyde_prompt


CANDIDATE_QUERIES = [
    "Can I get money instead of unused vacation days when I resign?",
    "Will the company pay if my child has to be admitted to a hospital?",
    "How much advance notice do I have to give before I can quit my job?",
    "What happens if I get into a fight with a colleague at work?",
    "Does my salary increase automatically every year or do I need to ask for it?",
]


def show_top(label, docs, n=2):
    print(f"  {label}:")
    for i, doc in enumerate(docs[:n], 1):
        category = doc.metadata.get("category", "MISSING")
        preview = doc.page_content[:150].replace("\n", " ")
        print(f"    [{i}] category={category} | {preview!r}")


def quick_check(pipeline, query):
    print("\n" + "=" * 80)
    print(f"QUERY: {query!r}")
    print("=" * 80)

    messages = hyde_prompt.format_messages(question=query)
    response = llm.invoke(messages)
    hypothetical_answer = response.content.strip()
    print(f"\n  HYPOTHETICAL ANSWER: {hypothetical_answer!r}")

    hybrid_raw = pipeline.hybrid_retriever.invoke(query)
    show_top("RAW hybrid_retriever (top 2)", hybrid_raw)

    hyde_raw = pipeline.hyde_retriever.invoke(query)
    show_top("RAW hyde_retriever (top 2)", hyde_raw)


def main():
    store = ChromaStore()
    pipeline = RetrievalPipeline(llm, store, k=5, final_k=4)

    for query in CANDIDATE_QUERIES:
        quick_check(pipeline, query)


if __name__ == "__main__":
    main()