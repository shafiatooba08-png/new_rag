import os
import re
from typing import Dict
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from rag.graph_state import RAGState
from rag.guardrails import NextBridgeGuardrail
from rag.intent import IntentDetector
from rag.search.web_search import WebSearch
from email_service.service import EmailService


# ======================================
# Prompts
# ======================================

rewrite_prompt = ChatPromptTemplate.from_template(
"""
Rewrite the user question into a complete standalone question.

Use conversation history to understand references like:
it, this, that, they, their.

Do not answer the question.
Only rewrite it.

Conversation History:

{history}

Current Question:

{question}

Standalone Question:
"""
)

doc_prompt = ChatPromptTemplate.from_template(
"""
You are a company document assistant.

Answer the question ONLY using the context below.

Rules:

1. Do not use your own knowledge.
2. Use only the provided documents.
3. Use conversation history only for references.
4. If answer is not present in context say:
"I could not find this information in the provided documents."
5. Do not mention document names.
6. Do not mention sources.
7. Return only the answer.
8. Keep the answer clear and concise.

Conversation History:

{history}

Context:

{context}

Question:

{question}

Answer:
"""
)

web_prompt = ChatPromptTemplate.from_template(
"""
You are a NextBridge company assistant.

Answer ONLY using the approved web context below.

Rules:

1. Do not use your own knowledge.
2. Use only the provided web context.
3. Do not mention sources.
4. Do not mention URLs.
5. Do not mention web search.
6. Return only the final answer.
7. Keep the answer clear and concise.

Context:

{context}

Question:

{question}

Answer:
"""
)

email_prompt = ChatPromptTemplate.from_template(
"""
You are a professional email writer.

Create a professional email using ONLY the company information below.

Return ONLY this format.

Subject:
<subject>

Body:
<body>

Company Information:

{context}

User Request:

{question}

End the email with:
Regards,
{sender_name}
"""
)


personal_email_prompt = ChatPromptTemplate.from_template(
"""
You are writing a short, professional email on behalf of an
employee, addressed to the person/department mentioned below.

The employee's reason/purpose:

{reason}

Original request (for extra context only, do not copy its wording):

{question}

Rules:
- Write in a formal, professional tone — the kind of email sent to
  a department or colleague at work. Avoid casual language like
  "Hi", "thanks", or overly friendly phrasing.
- Do NOT reference company policy or add any information beyond
  what the employee stated.
- Structure: a formal greeting, a clear statement of the issue or
  request in 2-3 sentences, and a professional closing line
  requesting appropriate action (e.g. "I would appreciate it if
  this could be looked into at your earliest convenience.").
- Do NOT invent a recipient name. Do NOT write a bracket placeholder
  like "[Recipient's Name]". Start with a neutral formal greeting
  such as "Dear Team," or "Dear Sir/Madam,".

Return ONLY this format.

Subject:
<subject>

Body:
<body>

End the email with:
Regards,
{sender_name}
"""
)

def _is_valid_email(email: str) -> bool:
    pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"
    return re.match(pattern, email) is not None


def _extract_email(text: str) -> str:
    if not text:
        return ""
    match = re.search(r"[\w\.-]+@[\w\.-]+\.\w+", text)
    return match.group(0) if match else text.strip()


def _format_docs_context(documents) -> str:
    parts = []
    for i, doc in enumerate(documents, start=1):
        parts.append(f"\nDocument {i}\n\nContent:\n\n{doc.page_content}\n")
    return "\n\n--------------------\n\n".join(parts)


def _format_web_context(web_results) -> str:
    return "\n\n".join(
        [f"\nTitle:\n\n{item['title']}\n\nContent:\n\n{item['content']}\n"
         for item in web_results]
    )


_CONFIRM_PHRASES = [
    "send it",
    "send the email",
    "send",
    "yes",
    "yeah",
    "yep",
    "yup",
    "sure",
    "ok",
    "okay",
    "go ahead",
    "confirm",
    "haan",
    "theek hai",
    "please send it",
    "please send the email"
]

# ======================================
# MAIN GRAPH (non-streaming: /ask and /email-draft use this)
# ======================================

def build_rag_graph(llm, pipeline, memory, web_search: WebSearch, pending_emails: dict):

    guardrail = NextBridgeGuardrail(llm)
    intent_detector = IntentDetector(llm)
    email_service = EmailService()

    def load_history(state: RAGState) -> RAGState:
        history = memory.get_history(state["session_id"])
        return {"history": history}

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
            return {"search_question": state["question"]}

        messages = rewrite_prompt.format_messages(
            history=history,
            question=state["question"]
        )
        response = llm.invoke(messages)
        return {"search_question": response.content.strip()}

    def guardrail_check(state: RAGState) -> RAGState:
        return {}

    def route_after_guardrail(state: RAGState) -> str:
        check_text = state.get("search_question") or state["question"]
        if guardrail.check(check_text):
            return "retrieve_docs"
        return "reject"

    def reject(state: RAGState) -> RAGState:
        answer = guardrail.rejection_message()
        memory.add_user_message(state["session_id"], state["question"])
        memory.add_ai_message(state["session_id"], answer)
        return {"answer": answer}

    def retrieve_docs(state: RAGState) -> RAGState:
        query = state["search_question"]
        documents = pipeline.retrieve(query)
        return {"documents": documents}
        

    def route_after_retrieve(state: RAGState) -> str:
        if state["documents"]:
            return "generate_doc_answer"
        return "web_search"

    def web_search_node(state: RAGState) -> RAGState:
        results = web_search.search(f"NextBridge company {state['search_question']}")
        return {"web_results": results}

    def route_after_web_search(state: RAGState) -> str:
        if state["web_results"]:
            return "generate_web_answer"
        return "no_answer"

    def generate_doc_answer(state: RAGState) -> RAGState:
        context = _format_docs_context(state["documents"])
        messages = doc_prompt.format_messages(
            history=state.get("history", ""),
            context=context,
            question=state["question"]
        )
        response = llm.invoke(messages)
        answer = response.content
        memory.add_user_message(state["session_id"], state["question"])
        memory.add_ai_message(state["session_id"], answer)
        return {"answer": answer}

    def generate_web_answer(state: RAGState) -> RAGState:
        context = _format_web_context(state["web_results"])
        messages = web_prompt.format_messages(context=context, question=state["question"])
        response = llm.invoke(messages)
        answer = response.content
        memory.add_user_message(state["session_id"], state["question"])
        memory.add_ai_message(state["session_id"], answer)
        return {"answer": answer}

    def no_answer(state: RAGState) -> RAGState:
        answer = "I could not find this information in the provided documents or approved web sources."
        memory.add_user_message(state["session_id"], state["question"])
        memory.add_ai_message(state["session_id"], answer)
        return {"answer": answer}

    def email_draft(state: RAGState) -> RAGState:
        if not guardrail.check(state["question"]):
            msg = guardrail.rejection_message()
            return {"email_subject": "Request", "email_body": msg, "answer": msg}

        topic = state["intent"].get("topic") or state["question"]
        documents = pipeline.retrieve(topic)
        

        sender_name = os.getenv("EMAIL_NAME", "")
        context = (
            "\n\n".join([doc.page_content for doc in documents])
            if documents else "No additional company information available."
        )

        messages = email_prompt.format_messages(
            context=context, question=state["question"], sender_name=sender_name
        )
        response = llm.invoke(messages)
        draft = response.content

        subject, body = "Company Information", draft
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

        pending_emails[state["session_id"]] = {
            "receiver": receiver,
            "subject": subject,
            "body": body
        }

        return {
            "receiver": receiver,
            "email_subject": subject,
            "email_body": body,
            "answer": answer
        }

    def send_email_node(state: RAGState) -> RAGState:
        pending = pending_emails.get(state["session_id"])

        if not pending:
            return {"answer": "There is no pending email to send."}

        email_service.send_email(
            to_email=pending["receiver"],
            subject=pending["subject"],
            body=pending["body"]
        )

        del pending_emails[state["session_id"]]

        return {"answer": "Email sent successfully."}

    graph = StateGraph(RAGState)

    graph.add_node("load_history", load_history)
    graph.add_node("check_confirmation", check_confirmation)
    graph.add_node("detect_intent", detect_intent)
    graph.add_node("guardrail_check", guardrail_check)
    graph.add_node("reject", reject)
    graph.add_node("rewrite_question", rewrite_question)
    graph.add_node("retrieve_docs", retrieve_docs)
    graph.add_node("web_search", web_search_node)
    graph.add_node("generate_doc_answer", generate_doc_answer)
    graph.add_node("generate_web_answer", generate_web_answer)
    graph.add_node("no_answer", no_answer)
    graph.add_node("email_draft", email_draft)
    graph.add_node("send_email", send_email_node)

    graph.set_entry_point("load_history")

    graph.add_edge("load_history", "check_confirmation")

    graph.add_conditional_edges(
        "check_confirmation",
        route_after_confirmation,
        {"send_email": "send_email", "detect_intent": "detect_intent"}
    )

    graph.add_conditional_edges(
        "detect_intent",
        route_after_intent,
        {"email_draft": "email_draft", "rewrite_question": "rewrite_question"}
    )

    graph.add_edge("rewrite_question", "guardrail_check")

    graph.add_conditional_edges(
        "guardrail_check",
        route_after_guardrail,
        {"retrieve_docs": "retrieve_docs", "reject": "reject"}
    )

    graph.add_conditional_edges(
        "retrieve_docs",
        route_after_retrieve,
        {"generate_doc_answer": "generate_doc_answer", "web_search": "web_search"}
    )

    graph.add_conditional_edges(
        "web_search",
        route_after_web_search,
        {"generate_web_answer": "generate_web_answer", "no_answer": "no_answer"}
    )

    graph.add_edge("reject", END)
    graph.add_edge("generate_doc_answer", END)
    graph.add_edge("generate_web_answer", END)
    graph.add_edge("no_answer", END)
    graph.add_edge("email_draft", END)
    graph.add_edge("send_email", END)

    return graph.compile()


# ======================================
# PREP GRAPH (streaming: /stream uses this)
# Same logic as above, but stops BEFORE the final LLM answer call,
# so chat.py can stream that last call token-by-token.
# ======================================

def build_prep_graph(llm, pipeline, memory, web_search: WebSearch, pending_emails: dict):

    guardrail = NextBridgeGuardrail(llm)
    intent_detector = IntentDetector(llm)
    email_service = EmailService()

    def load_history(state: RAGState) -> RAGState:
        history = memory.get_history(state["session_id"])
        return {"history": history}

    def check_confirmation(state: RAGState) -> RAGState:
        return {}

    def route_after_confirmation(state: RAGState) -> str:
        text = state["question"].strip().lower()
        if text in _CONFIRM_PHRASES and state["session_id"] in pending_emails:
            return "send_email_confirmed"
        return "detect_intent"

    def send_email_confirmed(state: RAGState) -> RAGState:
        pending = pending_emails.get(state["session_id"])

        if not pending:
            return {"answer": "There is no pending email to send.", "route": "final"}

        email_service.send_email(
            to_email=pending["receiver"],
            subject=pending["subject"],
            body=pending["body"]
        )

        del pending_emails[state["session_id"]]

        return {"answer": "Email sent successfully.", "route": "final"}

    def detect_intent(state: RAGState) -> RAGState:
        intent = intent_detector.detect(state["question"])
        return {"intent": intent}

    def route_after_intent(state: RAGState) -> str:
        if state["intent"].get("action") == "send_email":
            return "email_stub"
        return "rewrite_question"

    def rewrite_question(state: RAGState) -> RAGState:
        history = state.get("history", "")
        if not history:
            return {"search_question": state["question"]}
        messages = rewrite_prompt.format_messages(history=history, question=state["question"])
        response = llm.invoke(messages)
        return {"search_question": response.content.strip()}

    def guardrail_check(state: RAGState) -> RAGState:
        return {}

    def route_after_guardrail(state: RAGState) -> str:
        check_text = state.get("search_question") or state["question"]
        category = guardrail.classify(check_text)
        if category == "greeting":
            return "greet"
        if category == "on_topic":
            return "retrieve_docs"
        return "reject"

    def reject(state: RAGState) -> RAGState:
        answer = guardrail.rejection_message()
        return {"answer": answer, "route": "final"}
    
    def greet(state: RAGState) -> RAGState:
        answer = guardrail.greeting_message()
        return {"answer": answer, "route": "final"}
    
    def retrieve_docs(state: RAGState) -> RAGState:
        query = state["search_question"]
        documents = pipeline.retrieve(query)
        return {"documents": documents}

    def route_after_retrieve(state: RAGState) -> str:
        if state["documents"]:
            return "prepare_doc_answer"
        return "web_search"

    def web_search_node(state: RAGState) -> RAGState:
        results = web_search.search(f"NextBridge company {state['search_question']}")
        return {"web_results": results}

    def route_after_web_search(state: RAGState) -> str:
        if state["web_results"]:
            return "prepare_web_answer"
        return "no_answer"

    def prepare_doc_answer(state: RAGState) -> RAGState:
        context = _format_docs_context(state["documents"])
        return {"context": context, "route": "stream_doc"}

    def prepare_web_answer(state: RAGState) -> RAGState:
        context = _format_web_context(state["web_results"])
        return {"context": context, "route": "stream_web"}

    def no_answer(state: RAGState) -> RAGState:
        answer = "I could not find this information in the provided documents or approved web sources."
        return {"answer": answer, "route": "final"}

    def email_stub(state: RAGState) -> RAGState:
        return {"route": "email"}

    graph = StateGraph(RAGState)
    graph.add_node("load_history", load_history)
    graph.add_node("check_confirmation", check_confirmation)
    graph.add_node("send_email_confirmed", send_email_confirmed)
    graph.add_node("detect_intent", detect_intent)
    graph.add_node("guardrail_check", guardrail_check)
    graph.add_node("reject", reject)
    graph.add_node("greet", greet)
    graph.add_node("rewrite_question", rewrite_question)
    graph.add_node("retrieve_docs", retrieve_docs)
    graph.add_node("web_search", web_search_node)
    graph.add_node("prepare_doc_answer", prepare_doc_answer)
    graph.add_node("prepare_web_answer", prepare_web_answer)
    graph.add_node("no_answer", no_answer)
    graph.add_node("email_stub", email_stub)

    graph.set_entry_point("load_history")
    graph.add_edge("load_history", "check_confirmation")

    graph.add_conditional_edges(
        "check_confirmation",
        route_after_confirmation,
        {"send_email_confirmed": "send_email_confirmed", "detect_intent": "detect_intent"}
    )

    graph.add_conditional_edges(
        "detect_intent", route_after_intent,
        {"email_stub": "email_stub", "rewrite_question": "rewrite_question"}
    )
    graph.add_edge("rewrite_question", "guardrail_check")
    graph.add_conditional_edges(
        "guardrail_check", route_after_guardrail,
            {"retrieve_docs": "retrieve_docs", "reject": "reject", "greet": "greet"}
    )
    graph.add_conditional_edges(
        "retrieve_docs", route_after_retrieve,
        {"prepare_doc_answer": "prepare_doc_answer", "web_search": "web_search"}
    )
    graph.add_conditional_edges(
        "web_search", route_after_web_search,
        {"prepare_web_answer": "prepare_web_answer", "no_answer": "no_answer"}
    )

    graph.add_edge("reject", END)
    graph.add_edge("greet", END)
    graph.add_edge("prepare_doc_answer", END)
    graph.add_edge("prepare_web_answer", END)
    graph.add_edge("no_answer", END)
    graph.add_edge("email_stub", END)
    graph.add_edge("send_email_confirmed", END)

    return graph.compile()


# ======================================
# EMAIL ACKNOWLEDGEMENT
# Used by email_service/router.py + receiver.py when a department reply comes in
# ======================================

email_ack_prompt = ChatPromptTemplate.from_template(
"""
You are a company email assistant.

Generate a professional acknowledgement message
based ONLY on the department reply.

Rules:

1. Be polite and professional.
2. Do not create false information.
3. Do not invent names.
4. Do not use placeholders like:
   [Employee's Name]
   [Your Name]
5. Do not add a subject line.
6. Return only the email body.
7. Keep the acknowledgement short.


Previous Conversation:

{history}


Department Reply:

{reply}


Acknowledgement:
"""
)


def generate_email_acknowledgement(llm, memory, email_reply: str, session_id: str = "email") -> str:

    history = memory.get_history(session_id)

    messages = email_ack_prompt.format_messages(
        history=history,
        reply=email_reply
    )

    response = llm.invoke(messages)
    acknowledgement = response.content.strip()

    memory.add_user_message(session_id, email_reply)
    memory.add_ai_message(session_id, acknowledgement)

    return acknowledgement