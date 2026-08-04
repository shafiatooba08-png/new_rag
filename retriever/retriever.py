from vectorstore.chroma_store import ChromaStore


class Retriever:

    def __init__(self):
        self.store = ChromaStore()


    def get_retriever(self):

        vectorstore = self.store.load()

        retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={
        "score_threshold": 0.35,
        "k": 3
    }
)