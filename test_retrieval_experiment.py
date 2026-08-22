
print("1: TEST FILE STARTED")

# IMPORTANT:
# Import RetrievalPipeline before the LLM to avoid the
# Windows native import-order crash discovered during testing.
from retriever.pipeline import RetrievalPipeline
print("2: PIPELINE IMPORTED")

from llm.grok import llm
print("3: LLM IMPORTED")

from vectorstore.chroma_store import ChromaStore
print("4: CHROMA IMPORTED")


def main():

    print("\n5: MAIN STARTED")

    # ---------------------------------
    # Test Question
    # ---------------------------------

    question = "What happens if an employee does not successfully complete probation?"

    print("\n" + "=" * 80)
    print("QUERY")
    print("=" * 80)
    print(question)

    # ---------------------------------
    # Load Existing Chroma Database
    # ---------------------------------

    print("\n6: CREATING CHROMA STORE")

    chroma_store = ChromaStore()

    print("7: CHROMA STORE CREATED")

    # ---------------------------------
    # Create Existing Retrieval Pipeline
    # ---------------------------------

    print("\n8: CREATING RETRIEVAL PIPELINE")

    pipeline = RetrievalPipeline(
        llm=llm,
        chroma_store=chroma_store,
        k=5,
        final_k=4
    )

    print("9: RETRIEVAL PIPELINE CREATED")

    # ---------------------------------
    # Retrieve Documents
    # ---------------------------------

    print("\n10: STARTING RETRIEVAL")

    documents = pipeline.retrieve(question)

    print("11: RETRIEVAL COMPLETED")

    # ---------------------------------
    # Display Retrieved Chunks
    # ---------------------------------

    print("\n" + "=" * 80)
    print(f"RETRIEVED CHUNKS: {len(documents)}")
    print("=" * 80)

    for i, doc in enumerate(documents, start=1):

        print(f"\n{'-' * 80}")
        print(f"RANK {i}")
        print(f"{'-' * 80}")

        print("\nCONTENT:")
        print(doc.page_content)

        print("\nMETADATA:")
        print(doc.metadata)

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPLETED")
    print("=" * 80)


if __name__ == "__main__":

    print("\n12: CALLING MAIN")

    main()

