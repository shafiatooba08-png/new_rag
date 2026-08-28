from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

embedding_function = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"local_files_only": True}
)

store = Chroma(
    collection_name="qa_cache",
    embedding_function=embedding_function,
    persist_directory="data/chroma_db",
    collection_metadata={"hnsw:space": "cosine"}
)

store.delete_collection()
print("qa_cache collection cleared.")