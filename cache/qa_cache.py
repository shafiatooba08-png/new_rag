from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


class QACache:

    def __init__(self, similarity_threshold: float = 0.92):
        self.similarity_threshold = similarity_threshold

        self.embedding_function = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"local_files_only": True}
        )

        self.store = Chroma(
            collection_name="qa_cache",
            embedding_function=self.embedding_function,
            persist_directory="data/chroma_db",
            collection_metadata={"hnsw:space": "cosine"}
        )

    def lookup(self, question: str):
        results = self.store.similarity_search_with_score(question, k=1)
        if not results:
            return None

        doc, distance = results[0]
        similarity = max(0.0, min(1.0, 1 - distance))
        if similarity >= self.similarity_threshold:
            return doc.metadata.get("answer")
        return None

    def store_answer(self, question: str, answer: str):
        self.store.add_texts(
            texts=[question],
            metadatas=[{"answer": answer}]
        )