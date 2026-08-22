from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda


hyde_prompt = ChatPromptTemplate.from_template(
"""
You are a NextBridge company assistant.

Write a short, factual, policy-document-style passage that would
plausibly answer the question below, as if it were an excerpt from
an official NextBridge HR or company document.

Rules:

1. Write it as a declarative statement, not a question.
2. Do not say "I don't know" or hedge — invent plausible specific
   details in the style of a real policy document even if you are
   unsure of the exact figures.
3. Keep it to 2-4 sentences.
4. Return only the passage, nothing else.

Question:

{question}

Passage:
"""
)


def build_hyde_retriever(llm, chroma_store, k=5):
    """
    Returns a LangChain Runnable: query (str) -> list[Document]

    Instead of embedding the raw question, this generates a hypothetical
    answer passage with the LLM, embeds THAT passage using the same
    embedding_function the Chroma store was built with, and retrieves
    the k nearest chunks to that embedding.
    """
    embedding_function = chroma_store.embedding_function
    vector_store = chroma_store.vector_store

    def retrieve(query: str):
        messages = hyde_prompt.format_messages(question=query)
        response = llm.invoke(messages)
        hypothetical_answer = response.content.strip()

        if not hypothetical_answer:
            return []

        query_embedding = embedding_function.embed_query(hypothetical_answer)

        return vector_store.similarity_search_by_vector(
            embedding=query_embedding,
            k=k,
        )

    return RunnableLambda(retrieve)