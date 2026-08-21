from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


class ChromaStore:

    def __init__(self):

        self.embedding_function = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"local_files_only": True}
        )


        self.vector_store = Chroma(
            collection_name="company_documents",
            embedding_function=self.embedding_function,
            persist_directory="data/chroma_db"
        )


    def add_documents(self, chunks):

        self.vector_store.add_documents(chunks)


    def similarity_search(self, query, k=5):

        return self.vector_store.similarity_search(
            query=query,
            k=k
        )


    def as_retriever(self):

        return self.vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 3,
                "fetch_k": 10,
                "lambda_mult": 0.5
            }
        )