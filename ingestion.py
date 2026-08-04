from loaders.pdf_loader import PDFLoader
from splitters.text_splitter import TextSplitter
from vectorstore.chroma_store import ChromaStore


def main():

    print("Loading documents...")

    loader = PDFLoader()

    documents = loader.load(
        "data/documents"
    )

    print(
        f"Documents loaded: {len(documents)}"
    )


    print("Splitting documents...")

    splitter = TextSplitter()

    chunks = splitter.split(
        documents
    )

    print(
        f"Chunks created: {len(chunks)}"
    )


    print("Storing in Chroma...")

    store = ChromaStore()

    store.add_documents(
        chunks
    )


    print(
        "Knowledge base created successfully!"
    )


if __name__ == "__main__":
    main()