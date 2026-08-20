"""
Verification script for Chroma vector store.

Checks:
1. Total number of chunks stored
2. Category-wise breakdown (to confirm PDF category tagging worked)
3. Sample chunk content (to confirm text extraction is readable)

Run this from your project root (where vectorstore/ folder exists):
    python verify_chroma.py
"""

from collections import Counter
from vectorstore.chroma_store import ChromaStore


def main():
    print("=" * 60)
    print("CHROMA DB VERIFICATION")
    print("=" * 60)

    store = ChromaStore()

    # --- 1. Get raw collection data ---
    # .get() with no filters returns everything (documents + metadata)
    raw = store.vector_store.get(include=["documents", "metadatas"])

    total_chunks = len(raw["ids"])
    print(f"\nTotal chunks in Chroma: {total_chunks}")

    if total_chunks == 0:
        print("\n⚠️  WARNING: No chunks found in Chroma DB.")
        print("Did ingestion.py actually write to the same persist_directory?")
        return

    # --- 2. Category breakdown ---
    categories = [meta.get("category", "MISSING") for meta in raw["metadatas"]]
    category_counts = Counter(categories)

    print("\n--- Category Breakdown ---")
    for category, count in sorted(category_counts.items(), key=lambda x: -x[1]):
        print(f"  {category:30s} : {count}")

    if category_counts.get("general", 0) > total_chunks * 0.5:
        print("\n⚠️  WARNING: More than 50% of chunks fell into 'general' category.")
        print("This likely means filename keyword matching (CATEGORY_RULES) isn't matching your PDF filenames.")

    # --- 3. Source file breakdown (how many chunks per PDF) ---
    sources = [meta.get("source", "UNKNOWN") for meta in raw["metadatas"]]
    source_counts = Counter(sources)

    print(f"\n--- Chunks per Source PDF ({len(source_counts)} files) ---")
    for source, count in sorted(source_counts.items()):
        filename = source.split("\\")[-1].split("/")[-1]
        print(f"  {filename:50s} : {count}")

    # --- 4. Sample chunks (first 3) ---
    print("\n--- Sample Chunks ---")
    for i in range(min(3, total_chunks)):
        meta = raw["metadatas"][i]
        content = raw["documents"][i]
        print(f"\n[{i+1}] source: {meta.get('source')}")
        print(f"    category: {meta.get('category')}")
        print(f"    content preview: {content[:200]!r}")

    # --- 5. Quick similarity search sanity check ---
    print("\n--- Sample Similarity Search Test ---")
    test_query = "provident fund"
    results = store.similarity_search(test_query, k=3)
    print(f"Query: {test_query!r}")
    for i, doc in enumerate(results, start=1):
        print(f"\n  Result {i}:")
        print(f"    category: {doc.metadata.get('category')}")
        print(f"    source: {doc.metadata.get('source')}")
        print(f"    content preview: {doc.page_content[:150]!r}")

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()