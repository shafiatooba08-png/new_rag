from fastapi import APIRouter

from fastapi.responses import StreamingResponse

from api.dependencies import rag

from api.schemas.chat import (
    ChatRequest,
    ChatResponse
)


router = APIRouter(
    prefix="/chat",
    tags=["Chat"]
)



# ---------------------------------
# Normal RAG Response
# ---------------------------------

@router.post(
    "/ask",
    response_model=ChatResponse
)
def ask_question(
    request: ChatRequest
):

    answer = rag.ask(
        request.question,
        request.session_id
    )


    return {
        "answer": answer
    }



# ---------------------------------
# Streaming RAG Response
# ---------------------------------

@router.post(
    "/stream"
)
def stream_question(
    request: ChatRequest
):

    def generate():

        try:

            for token in rag.stream(
                request.question,
                request.session_id
            ):

                yield token


        except Exception as e:

            print(
                "STREAM ERROR:",
                e
            )

            yield f"\nError: {str(e)}"



    return StreamingResponse(

        generate(),

        media_type="text/plain"

    )



# ---------------------------------
# Email Draft Generation
# ---------------------------------

@router.post(
    "/email-draft"
)
def email_draft(
    request: ChatRequest
):

    draft = rag.generate_email_draft(
        request.question,
        request.session_id
    )


    return draft