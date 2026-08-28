from fastapi import APIRouter
from fastapi.responses import StreamingResponse
import logging

from api.dependencies import rag_graph, prep_graph, memory
from rag.graph import doc_prompt, web_prompt
from llm.grok import llm

from api.schemas.chat import ChatRequest, ChatResponse


router = APIRouter(prefix="/chat", tags=["Chat"])
logger = logging.getLogger(__name__)


# ---------------------------------
# Normal RAG Response
# ---------------------------------

@router.post("/ask", response_model=ChatResponse)
def ask_question(request: ChatRequest):
    config = {"configurable": {"thread_id": request.session_id}}
    try:
        result = rag_graph.invoke({
            "question": request.question,
            "session_id": request.session_id
        }, config=config)
    except Exception:
        logger.exception("Chat graph failed for session %s", request.session_id)
        raise
    return {"answer": result["answer"]}


# ---------------------------------
# Streaming RAG Response (real token-by-token)
# ---------------------------------

@router.post("/stream")
def stream_question(request: ChatRequest):

    def generate():
        try:
            state = prep_graph.invoke({
                "question": request.question,
                "session_id": request.session_id
            })

            route = state.get("route")

            # Guardrail reject ya no_answer — seedha final jawab
            if route == "final":
                answer = state["answer"]
                memory.add_user_message(request.session_id, request.question)
                memory.add_ai_message(request.session_id, answer)
                yield answer
                return

            # Email intent — is endpoint se stream nahi karte
            if route == "email":
                config = {"configurable": {"thread_id": request.session_id}}
                result = rag_graph.invoke({
                     "question": request.question,
                     "session_id": request.session_id
                    }, config=config)
                yield result["answer"]
                return

            # Doc ya Web context mil gaya — ab real streaming
            if route == "stream_doc":
                messages = doc_prompt.format_messages(
                    history=state.get("history", ""),
                    context=state["context"],
                    question=request.question
                )
            else:  # stream_web
                messages = web_prompt.format_messages(
                    context=state["context"],
                    question=request.question
                )

            full_answer = ""
            for chunk in llm.stream(messages):
                content = chunk if isinstance(chunk, str) else getattr(chunk, "content", "")
                if content:
                    full_answer += content
                    yield content

            memory.add_user_message(request.session_id, request.question)
            memory.add_ai_message(request.session_id, full_answer)

        except Exception as e:
            print("STREAM ERROR:", e)
            yield f"\nError: {str(e)}"

    return StreamingResponse(generate(), media_type="text/plain")


# ---------------------------------
# Email Draft Generation
# ---------------------------------

@router.post("/email-draft")
def email_draft(request: ChatRequest):
    config = {"configurable": {"thread_id": request.session_id}}
    result = rag_graph.invoke({
        "question": request.question,
        "session_id": request.session_id
    }, config=config)
    return {
        "subject": result.get("email_subject", ""),
        "body": result.get("email_body", "")
    }