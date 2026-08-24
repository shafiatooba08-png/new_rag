import sys
import types

if "langchain_community.chat_models.vertexai" not in sys.modules:
    _stub = types.ModuleType("langchain_community.chat_models.vertexai")

    class ChatVertexAI:
        pass

    _stub.ChatVertexAI = ChatVertexAI
    sys.modules["langchain_community.chat_models.vertexai"] = _stub

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["ANONYMIZED_TELEMETRY"] = "False"

import csv
import json
import uuid
import concurrent.futures

from vectorstore.chroma_store import ChromaStore
from llm.grok import llm
from rag.agentic_graph import build_crag_graph          # <-- naya graph
from retriever.pipeline import RetrievalPipeline          # <-- naya pipeline
from memory.storage import MemoryStorage
from rag.search.web_search import WebSearch
from ragas.run_config import RunConfig
from datasets import Dataset
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall


GROUND_TRUTH_CSV = "ground_truth.csv"
CACHE_FILE = "eval_cache_after.json"
FAILED_MARKERS = ("[TIMEOUT", "[ERROR")


def load_ground_truth(path):
    questions, ground_truths = [], []
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            q = row.get("Question") or row.get("question")
            a = row.get("Answer") or row.get("answer")
            if q and a:
                questions.append(q.strip())
                ground_truths.append(a.strip())
    return questions, ground_truths


def load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_cache(cache):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def run_pipeline(rag_graph, question):
    session_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}   # checkpointed graph ke liye zaroori

    result = rag_graph.invoke(
        {"question": question, "session_id": session_id},
        config=config,
    )

    answer = result.get("answer", "")
    documents = result.get("documents") or []

    if documents:
        contexts = [doc.page_content for doc in documents]
    else:
        # CRAG web-fallback path pe gaya to wahan se context lo
        web_results = result.get("web_results") or []
        contexts = [item.get("content", "") for item in web_results]

    return answer, contexts


def run_pipeline_with_timeout(rag_graph, question, timeout=120, max_attempts=2):
    for attempt in range(1, max_attempts + 1):
        executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
        future = executor.submit(run_pipeline, rag_graph, question)
        try:
            result = future.result(timeout=timeout)
            executor.shutdown(wait=False)
            return result
        except concurrent.futures.TimeoutError:
            print(f"    -> TIMED OUT after {timeout}s (attempt {attempt}/{max_attempts})")
            executor.shutdown(wait=False, cancel_futures=True)
        except Exception as e:
            print(f"    -> ERROR: {e} (attempt {attempt}/{max_attempts})")
            executor.shutdown(wait=False, cancel_futures=True)

    print(f"    -> giving up after {max_attempts} attempts, skipping this question")
    return "[ERROR - no answer generated]", []


def main():
    print("Loading ground truth questions/answers...")
    questions, ground_truths = load_ground_truth(GROUND_TRUTH_CSV)
    print(f"Loaded {len(questions)} question/answer pairs.\n")

    print("Setting up AFTER pipeline (hybrid + self-query + HyDE + rerank + CRAG/Self-RAG)...")
    store = ChromaStore()
    web_search = WebSearch()
    pipeline = RetrievalPipeline(llm, store)
    memory = MemoryStorage()
    pending_emails = {}
    rag_graph = build_crag_graph(llm, pipeline, memory, web_search, pending_emails)
    print("Pipeline ready.\n")

    # Judge-LLM ke liye wahi stable connection reuse karo jo pipeline mein
    # already kaam kar raha hai — alag bade model (qwen3.5:122b) pe depend
    # nahi karna, wo unstable tunnel pe timeout de raha tha.
    ragas_llm = LangchainLLMWrapper(llm)
    ragas_embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    )

    cache = load_cache()
    answers, contexts_list = [], []
    for i, question in enumerate(questions, start=1):
        cached = cache.get(question)
        if cached and not cached["answer"].startswith(FAILED_MARKERS):
            print(f"[{i}/{len(questions)}] Skipping (already succeeded): {question}")
            answer, contexts = cached["answer"], cached["contexts"]
        else:
            print(f"[{i}/{len(questions)}] Running: {question}")
            answer, contexts = run_pipeline_with_timeout(rag_graph, question, timeout=120)
            print(f"    -> answer: {answer[:100]}...")
            print(f"    -> retrieved {len(contexts)} context chunk(s)")
            cache[question] = {"answer": answer, "contexts": contexts}
            save_cache(cache)   # har question ke baad save, taake progress kabhi na khoye

        answers.append(answer)
        contexts_list.append(contexts)

    print("\nBuilding RAGAS dataset...")
    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts_list,
        "ground_truth": ground_truths,
    })

    print("Running RAGAS evaluation...\n")
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=ragas_llm,
        embeddings=ragas_embeddings,
        run_config=RunConfig(timeout=180, max_workers=1, max_retries=2),
    )

    print("=" * 80)
    print("RAGAS RESULTS (AFTER)")
    print("=" * 80)
    print(result)

    df = result.to_pandas()
    df.to_csv("ragas_results_after.csv", index=False)
    print("\nSaved per-question breakdown to ragas_results_after.csv")


if __name__ == "__main__":
    main()