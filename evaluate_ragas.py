"""
RAGAS evaluation for the NextBridge RAG pipeline.

What this does:
1. Loads questions + ground_truth answers from ground_truth.csv
2. Runs each question through the ACTUAL production graph (build_rag_graph)
   -- same graph api/routers/chat.py uses for /ask
3. Captures the generated answer AND the retrieved document contexts
4. Feeds everything to RAGAS and prints faithfulness / answer_relevancy /
   context_precision / context_recall scores

Run from project root: python evaluate_ragas.py

Requires: ground_truth.csv in the project root with columns: Question, Answer
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import csv
import uuid

from vectorstore.chroma_store import ChromaStore
from llm.grok import llm
from rag.graph import build_rag_graph
from memory.storage import MemoryStorage
from rag.search.web_search import WebSearch
from ragas.run_config import RunConfig
from datasets import Dataset
from langchain_ollama import ChatOllama
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)


GROUND_TRUTH_CSV = "ground_truth.csv"


def load_ground_truth(path):
    questions, ground_truths = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # tolerate either "Question"/"Answer" or lowercase headers
            q = row.get("Question") or row.get("question")
            a = row.get("Answer") or row.get("answer")
            if q and a:
                questions.append(q.strip())
                ground_truths.append(a.strip())
    return questions, ground_truths


def run_pipeline(rag_graph, question):
    """Runs one question through the real production graph and pulls out
    the answer plus the raw text of whatever documents were retrieved."""
    session_id = str(uuid.uuid4())  # fresh session per question -> no history bleed-through

    result = rag_graph.invoke({
        "question": question,
        "session_id": session_id,
    })

    answer = result.get("answer", "")

    # documents is only populated on the doc-answer path; if it fell through
    # to web search or "no_answer", contexts will be empty -- that's
    # meaningful signal, not a bug in this script.
    documents = result.get("documents") or []
    contexts = [doc.page_content for doc in documents]

    return answer, contexts


def main():
    print("Loading ground truth questions/answers...")
    questions, ground_truths = load_ground_truth(GROUND_TRUTH_CSV)
    print(f"Loaded {len(questions)} question/answer pairs.\n")

    print("Setting up pipeline (same objects api/dependencies.py builds)...")
    store = ChromaStore()
    web_search = WebSearch()
    retriever = store.as_retriever()
    memory = MemoryStorage()
    pending_emails = {}
    rag_graph = build_rag_graph(llm, retriever, memory, web_search, pending_emails)
    print("Pipeline ready.\n")
    
    ragas_llm = LangchainLLMWrapper(
        ChatOllama(
            model="qwen3.5:122b",
            base_url="https://relation-creature-tap-bradley.trycloudflare.com",
            temperature=0,
        )
    )
    
    ragas_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    )
        
    answers, contexts_list = [], []

    for i, question in enumerate(questions, start=1):
        print(f"[{i}/{len(questions)}] Running: {question}")
        answer, contexts = run_pipeline(rag_graph, question)
        print(f"    -> answer: {answer[:100]}...")
        print(f"    -> retrieved {len(contexts)} context chunk(s)")
        answers.append(answer)
        contexts_list.append(contexts)

    print("\nBuilding RAGAS dataset...")
    data = {
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    }
    dataset = Dataset.from_dict(data)

    print("Running RAGAS evaluation (this calls the LLM several times per row, may take a while)...\n")
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=RunConfig(timeout=180, max_workers=1),
    )

    print("=" * 80)
    print("RAGAS RESULTS")
    print("=" * 80)
    print(result)

    df = result.to_pandas()
    df.to_csv("ragas_results.csv", index=False)
    print("\nSaved per-question breakdown to ragas_results.csv")


if __name__ == "__main__":
    main()