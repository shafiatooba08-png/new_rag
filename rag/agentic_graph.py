import os
import sqlite3
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from cache.qa_cache import QACache

from rag.graph_state import RAGState
from rag.guardrails import NextBridgeGuardrail
from rag.intent import IntentDetector
from rag.search.web_search import WebSearch
from email_service.service import EmailService

# Reuse existing prompts / helpers so doc formatting, email formatting,
# and standalone-question rewriting stay identical to the production graph.
from rag.graph import (
    rewrite_prompt,
    doc_prompt,
    web_prompt,
    email_prompt,
    personal_email_prompt,
    _format_docs_context,
    _format_web_context,
    _is_valid_email,
    _extract_email,
    _CONFIRM_PHRASES,
)


# ======================================
# CRAG prompts
# ======================================

grade_prompt = ChatPromptTemplate.from_template(
"""
You are a grader assessing whether retrieved documents are enough
to answer a user's question.

Question:

{question}

Retrieved Documents:

{context}

Instructions:

- Respond with exactly "sufficient" if the documents contain enough
  relevant information to answer the question.
- Respond with exactly "insufficient" if the documents are empty,
  irrelevant, or clearly not enough to answer the question.

Do not explain your reasoning. Answer with only one word.

Grade:
"""
)

corrective_rewrite_prompt = ChatPromptTemplate.from_template(
"""
The search query below failed to retrieve documents relevant enough
to answer the question.

Original Question:

{question}

Previous Search Query (this one did not work well):

{previous_query}

Rewrite the search query to improve retrieval. Try different keywords
or a broader/narrower phrasing.

Output ONLY ONE single-line search query. Do not output multiple
options, do not use quotes, do not use bullet points or numbered lists,
and do not explain your answer.

New Search Query:
"""
)


# ======================================
# Self-RAG prompts
# ======================================

critique_prompt = ChatPromptTemplate.from_template(
"""
You are checking whether an AI-generated answer is fully supported by
the context it was given.

Question:

{question}

Context (the ONLY source the answer was allowed to use):

{context}

Generated Answer:

{answer}

Instructions:

- Respond with exactly "grounded" ONLY if BOTH of these are true:
  1. Every claim in the answer is directly supported by the context above.
  2. The context itself is clearly about NextBridge or the specific
     topic asked in the question (not a generic, unrelated, or
     third-party company's policy/article).
- Respond with exactly "not_grounded" if the answer adds information,
  facts, or claims that are not present in the context, OR if the
  context itself is generic/unrelated to NextBridge and the question's
  topic — even if the answer accurately reflects that unrelated context.

Do not explain your reasoning. Answer with only one word.

Critique:
"""
)
classify_prompt = ChatPromptTemplate.from_template(
    """
    You are classifying how difficult a question will be to answer using
document retrieval.
Question:

{question}

Instructions:
- Respond with exactly "simple" if this is a short, direct, single-fact
  lookup question (e.g. asking for one specific policy, name, number,
  or definition).
- Respond with exactly "complex" if the question requires combining
  multiple pieces of information, involves reasoning, hypotheticals,
  edge cases, or is ambiguous / open-ended.

Do not explain your reasoning. Answer with only one word.

Classification:
"""
)

decompose_prompt = ChatPromptTemplate.from_template(
"""
You are splitting a user's question into separate, independent
sub-questions so each can be searched for individually.

Question:

{question}

Instructions:
- If the question asks about only ONE thing, output just that one
  question unchanged.
- If the question combines MULTIPLE distinct things (e.g. asks about
  two or more different people, policies, or topics), split it into
  separate standalone questions — one per line.
- Each sub-question must be understandable on its own, without
  needing the others for context.
- Do NOT answer the questions. Do NOT add numbering, bullets, or
  extra commentary. Output ONLY the question(s), one per line.

Sub-questions:
"""
)

def _add_disclaimer(answer: str, kind: str) -> str:
    if kind == "doc":
        note = "\n\n(Note: this answer could not be fully verified against the company documents.)"
    else:
        note = "\n\n(Note: this is general information from the web and is not a confirmed NextBridge policy.)"
    return answer + note


def build_crag_graph(llm, pipeline, memory, web_search: WebSearch, pending_emails: dict, max_retries: int = 2):

    guardrail = NextBridgeGuardrail(llm)
    intent_detector = IntentDetector(llm)
    email_service = EmailService()
    qa_cache = QACache()    

    # ---------- existing-behavior nodes (unchanged from rag/graph.py) ----------

    def load_history(state: RAGState) -> RAGState:
        history = memory.get_history(state["session_id"])
        return {"history": history}
    
    def cache_check(state: RAGState) -> RAGState:
        cached_answer = qa_cache.lookup(state["question"])
        if cached_answer:
            return {"answer": cached_answer, "route": "cache_hit"}
        print(f"[Cache] MISS for question: {state['question']}")
        return {"route": "cache_miss"}
    def route_after_cache(state: RAGState) -> str:
        if state.get("route") == "cache_hit":
            return "cache_hit_end"
        return "check_confirmation"
    def cache_hit_end(state: RAGState) -> RAGState:
        memory.add_user_message(state["session_id"], state["question"])
        memory.add_ai_message(state["session_id"], state["answer"])
        return {}
    
    def check_confirmation(state: RAGState) -> RAGState:
        return {}

    def route_after_confirmation(state: RAGState) -> str:
        text = state["question"].strip().lower()
        if text in _CONFIRM_PHRASES and state["session_id"] in pending_emails:
            return "send_email"
        return "detect_intent"

    def detect_intent(state: RAGState) -> RAGState:
        intent = intent_detector.detect(state["question"])
        return {"intent": intent}

    def route_after_intent(state: RAGState) -> str:
        if state["intent"].get("action") == "send_email":
            return "email_draft"
        return "rewrite_question"

    def rewrite_question(state: RAGState) -> RAGState:
        history = state.get("history", "")
        if not history:
            search_question = state["question"]
        else:
            messages = rewrite_prompt.format_messages(history=history, question=state["question"])
            response = llm.invoke(messages)
            search_question = response.content.strip()

        # reset both loop counters every time we start a fresh question
        return {"search_question": search_question, "retry_count": 0, "critique_retry_count": 0}
    
    def classify_query(state: RAGState) -> RAGState:
        messages = classify_prompt.format_messages(question=state["question"])
        response = llm.invoke(messages)
        raw = response.content.strip().lower()
        complexity = "simple" if ("simple" in raw and "complex" not in raw) else "complex"
        print(f"[Adaptive Routing] classify_query -> {complexity}")
        return {"query_complexity": complexity}

    # ---------- single guardrail check on the whole (unsplit) question ----------
    def guardrail_check(state: RAGState) -> RAGState:
        return {}

    def route_after_guardrail(state: RAGState) -> str:
        check_text = state.get("search_question") or state["question"]
        category = guardrail.classify(check_text)
        if category == "greeting":
            return "greet"
        if category == "on_topic":
            return "decompose_query"
        return "reject"
    def greet(state: RAGState) -> RAGState:
        answer = guardrail.greeting_message()
        memory.add_user_message(state["session_id"], state["question"])
        memory.add_ai_message(state["session_id"], answer)
        return {"answer": answer}

    def decompose_query(state: RAGState) -> RAGState:
        messages = decompose_prompt.format_messages(question=state["search_question"])
        response = llm.invoke(messages)
        lines = [line.strip() for line in response.content.strip().split("\n") if line.strip()]
        if not lines:
            lines = [state["search_question"]]
        print(f"[Decompose] '{state['search_question']}' -> {lines}")
        return {"sub_questions": lines}

    def reject(state: RAGState) -> RAGState:
        answer = guardrail.rejection_message()
        memory.add_user_message(state["session_id"], state["question"])
        memory.add_ai_message(state["session_id"], answer)
        return {"answer": answer}

    def retrieve_docs(state: RAGState) -> RAGState:
        sub_questions = state.get("sub_questions") or [state["search_question"]]

        all_documents = []
        seen = set()

        for sub_q in sub_questions:
            docs = pipeline.retrieve(sub_q, use_hyde=False, use_rag_fusion=True)
            for doc in docs:
                key = doc.page_content[:200]
                if key not in seen:
                    seen.add(key)
                    all_documents.append(doc)

        print(f"[Decompose] retrieved {len(all_documents)} unique documents across {len(sub_questions)} sub-question(s)")
        return {"documents": all_documents}
    
    def route_after_retrieve(state: RAGState) -> str:
        
        return "grade_documents"

    # ---------- CRAG grading + corrective loop ----------

    def grade_documents(state: RAGState) -> RAGState:
        documents = state.get("documents") or []
        if not documents:
            print("[CRAG] grade_documents: no documents retrieved -> insufficient")
            return {"grade": "insufficient"}

        context = _format_docs_context(documents)
        messages = grade_prompt.format_messages(question=state["question"], context=context)
        response = llm.invoke(messages)
        raw = response.content.strip().lower()

        grade = "sufficient" if ("sufficient" in raw and "insufficient" not in raw) else "insufficient"
        print(f"[CRAG] grade_documents: retry_count={state.get('retry_count', 0)} -> grade={grade}")
        return {"grade": grade}
    
    def route_after_grade(state: RAGState) -> str:
        if state["grade"] == "sufficient":
            return "generate_doc_answer"

        if state.get("query_complexity") == "simple":
            print("[Adaptive Routing] simple query graded insufficient -> skip retries, go to web_search")
            return "web_search"

        retry_count = state.get("retry_count", 0)
        if retry_count < max_retries:
            return "corrective_rewrite"
        print(f"[CRAG] retries exhausted ({retry_count}/{max_retries}) -> falling back to web_search")
        return "web_search"


    def corrective_rewrite(state: RAGState) -> RAGState:
        retry_count = state.get("retry_count", 0)
        messages = corrective_rewrite_prompt.format_messages(
            question=state["question"],
            previous_query=state.get("search_question", state["question"]),
        )
        response = llm.invoke(messages)
        new_query = response.content.strip()
        print(f"[CRAG] corrective_rewrite: '{state.get('search_question')}' -> '{new_query}' (attempt {retry_count + 1})")
        return {"search_question": new_query, "sub_questions": [new_query], "retry_count": retry_count + 1}

    # ---------- web fallback ----------

    def web_search_node(state: RAGState) -> RAGState:
        results = web_search.search(f"NextBridge company {state['search_question']}")
        return {"web_results": results}

    def route_after_web_search(state: RAGState) -> str:
        if state["web_results"]:
            return "generate_web_answer"
        return "no_answer"

    # ---------- generation ----------
    def generate_doc_answer(state: RAGState) -> RAGState:
        import time
        t0 = time.time()

        context = _format_docs_context(state["documents"])
        messages = doc_prompt.format_messages(
            history=state.get("history", ""), context=context, question=state["question"]
        )
        response = llm.invoke(messages)

        elapsed = time.time() - t0
        meta = response.response_metadata
        print(f"\n[METRICS] wall_clock={elapsed:.2f}s | "
          f"prompt_tokens={meta.get('prompt_eval_count')} | "
          f"output_tokens={meta.get('eval_count')} | "
          f"total_duration_ms={meta.get('total_duration', 0)/1e6:.0f}")

        return {"answer": response.content}

    def generate_web_answer(state: RAGState) -> RAGState:
        context = _format_web_context(state["web_results"])
        messages = web_prompt.format_messages(context=context, question=state["question"])
        response = llm.invoke(messages)
        return {"answer": response.content}

    def no_answer(state: RAGState) -> RAGState:
        answer = "I could not find this information in the provided documents or approved web sources."
        memory.add_user_message(state["session_id"], state["question"])
        memory.add_ai_message(state["session_id"], answer)
        return {"answer": answer}

    # ---------- Self-RAG: critique doc answer, allow ONE regenerate, else disclaimer ----------

    def critique_doc_answer(state: RAGState) -> RAGState:
        context = _format_docs_context(state["documents"])
        messages = critique_prompt.format_messages(
            question=state["question"], context=context, answer=state["answer"]
        )
        response = llm.invoke(messages)
        raw = response.content.strip().lower()
        critique = "grounded" if ("grounded" in raw and "not_grounded" not in raw) else "not_grounded"
        print(f"[Self-RAG] critique_doc_answer: critique_retry_count={state.get('critique_retry_count', 0)} -> {critique}")
        return {"critique": critique}

    def route_after_doc_critique(state: RAGState) -> str:
        if state["critique"] == "grounded":
            return "finalize_doc_answer"

        retry_count = state.get("critique_retry_count", 0)
        if retry_count < 1:
            return "regenerate_doc_answer"
        print(f"[Self-RAG] doc critique still not_grounded after regenerate -> adding disclaimer")
        return "add_doc_disclaimer"

    def regenerate_doc_answer(state: RAGState) -> RAGState:
        context = _format_docs_context(state["documents"])
        strict_note = (
            "\n\nIMPORTANT: Your previous answer included information not present in "
            "the context. Use ONLY facts explicitly stated in the context below. "
            "If something is not stated, say it is not available."
        )
        messages = doc_prompt.format_messages(
            history=state.get("history", ""), context=context + strict_note, question=state["question"]
        )
        response = llm.invoke(messages)
        retry_count = state.get("critique_retry_count", 0)
        return {"answer": response.content, "critique_retry_count": retry_count + 1}

    def add_doc_disclaimer(state: RAGState) -> RAGState:
        return {"answer": _add_disclaimer(state["answer"], "doc")}

    def finalize_doc_answer(state: RAGState) -> RAGState:
        memory.add_user_message(state["session_id"], state["question"])
        memory.add_ai_message(state["session_id"], state["answer"])
        if state.get("critique") == "grounded":
            qa_cache.store_answer(state["question"], state["answer"])
        return {}

    # ---------- Self-RAG: critique web answer, no regenerate, straight to disclaimer ----------

    def critique_web_answer(state: RAGState) -> RAGState:
        context = _format_web_context(state["web_results"])
        messages = critique_prompt.format_messages(
            question=state["question"], context=context, answer=state["answer"]
        )
        response = llm.invoke(messages)
        raw = response.content.strip().lower()
        critique = "grounded" if ("grounded" in raw and "not_grounded" not in raw) else "not_grounded"
        print(f"[Self-RAG] critique_web_answer -> {critique}")
        return {"critique": critique}

    def route_after_web_critique(state: RAGState) -> str:
        if state["critique"] == "grounded":
            return "finalize_web_answer"
        return "add_web_disclaimer"

    def add_web_disclaimer(state: RAGState) -> RAGState:
        return {"answer": _add_disclaimer(state["answer"], "web")}

    def finalize_web_answer(state: RAGState) -> RAGState:
        memory.add_user_message(state["session_id"], state["question"])
        memory.add_ai_message(state["session_id"], state["answer"])
        if state.get("critique") == "grounded":
           qa_cache.store_answer(state["question"], state["answer"])
        return {}

    # ---------- email (unchanged) ----------

    def email_draft(state: RAGState) -> RAGState:
        if not guardrail.check(state["question"]):
            msg = guardrail.rejection_message()
            return {"email_subject": "Request", "email_body": msg, "answer": msg}

        reason = state["intent"].get("reason") or state["question"]
        sender_name = os.getenv("EMAIL_NAME", "")

        messages = personal_email_prompt.format_messages(
            reason=reason, question=state["question"], sender_name=sender_name
        )
        response = llm.invoke(messages)
        draft = response.content

        subject, body = "Request", draft
        if "Subject:" in draft and "Body:" in draft:
            parts = draft.split("Body:", 1)
            subject = parts[0].replace("Subject:", "").strip()
            body = parts[1].strip()

        receiver = _extract_email(state["intent"].get("receiver") or state["question"])
        if not _is_valid_email(receiver):
            return {"answer": "Please provide a valid recipient email address."}

        answer = (
            f"Email Draft\n\nTo: {receiver}\n\nSubject: {subject}\n\n{body}\n\n"
            "Do you want me to send this email?"
        )
        pending_emails[state["session_id"]] = {"receiver": receiver, "subject": subject, "body": body}
        return {"receiver": receiver, "email_subject": subject, "email_body": body, "answer": answer}

    def send_email_node(state: RAGState) -> RAGState:
        pending = pending_emails.get(state["session_id"])
        if not pending:
            return {"answer": "There is no pending email to send."}

        email_service.send_email(to_email=pending["receiver"], subject=pending["subject"], body=pending["body"])
        del pending_emails[state["session_id"]]
        return {"answer": "Email sent successfully."}

    # ======================================
    # Wire the graph
    # ======================================

    graph = StateGraph(RAGState)

    graph.add_node("load_history", load_history)
    graph.add_node("check_confirmation", check_confirmation)
    graph.add_node("detect_intent", detect_intent)
    graph.add_node("rewrite_question", rewrite_question)
    graph.add_node("classify_query", classify_query)
    graph.add_node("guardrail_check", guardrail_check)
    graph.add_node("decompose_query", decompose_query)
    graph.add_node("reject", reject)
    graph.add_node("retrieve_docs", retrieve_docs)
    graph.add_node("grade_documents", grade_documents)
    graph.add_node("corrective_rewrite", corrective_rewrite)
    graph.add_node("web_search", web_search_node)

    graph.add_node("generate_doc_answer", generate_doc_answer)
    graph.add_node("critique_doc_answer", critique_doc_answer)
    graph.add_node("regenerate_doc_answer", regenerate_doc_answer)
    graph.add_node("add_doc_disclaimer", add_doc_disclaimer)
    graph.add_node("finalize_doc_answer", finalize_doc_answer)

    graph.add_node("generate_web_answer", generate_web_answer)
    graph.add_node("critique_web_answer", critique_web_answer)
    graph.add_node("add_web_disclaimer", add_web_disclaimer)
    graph.add_node("finalize_web_answer", finalize_web_answer)

    graph.add_node("no_answer", no_answer)
    graph.add_node("email_draft", email_draft)
    graph.add_node("send_email", send_email_node)

    graph.add_node("cache_check", cache_check)
    graph.add_node("cache_hit_end", cache_hit_end)
    
    graph.set_entry_point("load_history")
    graph.add_edge("load_history", "cache_check")
    
    graph.add_conditional_edges(
        "cache_check", route_after_cache,
        {"cache_hit_end": "cache_hit_end", "check_confirmation": "check_confirmation"},
    )
    graph.add_edge("cache_hit_end", END)

    graph.add_conditional_edges(
        "check_confirmation", route_after_confirmation,
        {"send_email": "send_email", "detect_intent": "detect_intent"},
    )
    graph.add_conditional_edges(
        "detect_intent", route_after_intent,
        {"email_draft": "email_draft", "rewrite_question": "rewrite_question"},
    )

    # FIX: this edge was missing — without it the graph dead-ends after rewrite_question
    graph.add_edge("rewrite_question", "classify_query")

    graph.add_node("greet", greet)
    graph.add_edge("classify_query", "guardrail_check")
    graph.add_conditional_edges(
        "guardrail_check", route_after_guardrail,
        {"decompose_query": "decompose_query", "reject": "reject", "greet": "greet"},
    )
    graph.add_edge("greet", END)
    graph.add_edge("decompose_query", "retrieve_docs")

    # CRAG loop
    graph.add_conditional_edges(
         "retrieve_docs", route_after_retrieve,
         {"generate_doc_answer": "generate_doc_answer", "grade_documents": "grade_documents"},
         
        )
    graph.add_conditional_edges(
        "grade_documents", route_after_grade,
        {
            "generate_doc_answer": "generate_doc_answer",
            "corrective_rewrite": "corrective_rewrite",
            "web_search": "web_search",
        },
    )
    graph.add_edge("corrective_rewrite", "retrieve_docs")  # THE CRAG LOOP
    
    
    # doc-answer Self-RAG loop
    graph.add_edge("generate_doc_answer", "critique_doc_answer")
    graph.add_conditional_edges(
        "critique_doc_answer", route_after_doc_critique,
        {
            "finalize_doc_answer": "finalize_doc_answer",
            "regenerate_doc_answer": "regenerate_doc_answer",
            "add_doc_disclaimer": "add_doc_disclaimer",
        },
    )
    graph.add_edge("regenerate_doc_answer", "critique_doc_answer")  # THE SELF-RAG LOOP (max 1x)
    graph.add_edge("add_doc_disclaimer", "finalize_doc_answer")
    graph.add_edge("finalize_doc_answer", END)

    # web-answer Self-RAG check (no regenerate, straight disclaimer)
    graph.add_conditional_edges(
        "web_search", route_after_web_search,
        {"generate_web_answer": "generate_web_answer", "no_answer": "no_answer"},
    )
    graph.add_edge("generate_web_answer", "critique_web_answer")
    graph.add_conditional_edges(
        "critique_web_answer", route_after_web_critique,
        {"finalize_web_answer": "finalize_web_answer", "add_web_disclaimer": "add_web_disclaimer"},
    )
    graph.add_edge("add_web_disclaimer", "finalize_web_answer")
    graph.add_edge("finalize_web_answer", END)

    graph.add_edge("reject", END)
    graph.add_edge("no_answer", END)
    graph.add_edge("email_draft", END)
    graph.add_edge("send_email", END)

    conn = sqlite3.connect("crag_checkpoints.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    return graph.compile(checkpointer=checkpointer)