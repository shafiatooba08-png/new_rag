"""
Test script for retriever/hybrid_retriever.py

Checks:
1. Hybrid retriever builds successfully (BM25 + Dense combine without error)
2. For a set of sample queries (one per major category), see what chunks come back
3. Manually inspect: are the returned chunks actually relevant to the query?

Run this from your project root:
    python test_hybrid_retriever.py
"""

from vectorstore.chroma_store import ChromaStore
from retriever.hybrid_retriever import build_hybrid_retriever


# One representative query per major category present in your Chroma DB.
# Feel free to edit/add queries that match real questions your users will ask.
TEST_QUERIES = [
    ("provident fund withdrawal process", "provident_fund"),
    ("list of panel hospitals", "hospital_list"),
    ("OPD claim form", "medical_claim_form"),
    ("harassment policy complaint procedure", "harassment_policy"),
    ("discount at diagnostic centres", "discount_list"),
    ("employee handbook leave policy", "employee_handbook"),
    ("ISO 9001 quality policy", "iso_policy"),
]


def main():
    print("=" * 70)
    print("HYBRID RETRIEVER TEST (BM25 + Dense)")
    print("=" * 70)

    store = ChromaStore()
    hybrid_retriever = build_hybrid_retriever(store, k=5)

    for query, expected_category in TEST_QUERIES:
        print("\n" + "-" * 70)
        print(f"QUERY: {query!r}")
        print(f"Expected category (for reference only, hybrid does NOT filter by category): {expected_category}")
        print("-" * 70)

        results = hybrid_retriever.invoke(query)

        if not results:
            print("  ⚠️  No results returned!")
            continue

        for i, doc in enumerate(results, start=1):
            category = doc.metadata.get("category", "MISSING")
            source = doc.metadata.get("source", "UNKNOWN").split("\\")[-1].split("/")[-1]
            match_marker = "✅" if category == expected_category else "  "
            print(f"\n  [{i}] {match_marker} category: {category:25s} source: {source}")
            print(f"      preview: {doc.page_content[:150]!r}")

    print("\n" + "=" * 70)
    print("DONE — manually review above: are top results relevant to each query?")
    print("=" * 70)


if __name__ == "__main__":
    main()