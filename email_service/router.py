from fastapi import APIRouter
from pydantic import BaseModel

from .service import EmailService
from .receiver import EmailReceiver

from api.dependencies import llm, memory


router = APIRouter(
    prefix="/email",
    tags=["Email"]
)



email_service = EmailService()



# Connect Email Receiver with RAG (LangGraph version)

email_receiver = EmailReceiver(
    llm=llm,
    memory=memory
)



# =============================
# Email Request Schema
# =============================


class EmailRequest(BaseModel):

    to_email: str

    subject: str

    body: str




# =============================
# Send Email
# =============================


@router.post("/send")
def send_email(
    request: EmailRequest
):


    response = email_service.send_email(

        to_email=request.to_email,

        subject=request.subject,

        body=request.body

    )


    return {

        "message": "Email sent successfully",

        "data": response

    }




# =============================
# Manual Reply Receive
# =============================


class EmailReply(BaseModel):

    from_email: str

    subject: str

    body: str




@router.post("/receive")
def receive_reply(
    request: EmailReply
):


    response = email_receiver.process_reply(

        from_email=request.from_email,

        subject=request.subject,

        body=request.body

    )


    return {

        "message": "Reply received",

        "data": response

    }




# =============================
# CHECK INBOX FOR NEW REPLIES
# =============================


@router.get("/check")
def check_email_replies():


    replies = email_receiver.check_replies()



    # No new emails

    if not replies:


        return {

            "message": "No new email replies found",

            "count": 0,

            "data": []

        }



    results = []



    for email in replies:



        acknowledgement = (

            email_receiver.process_reply(

                from_email=email.get("sender"),

                subject=email.get("subject"),

                body=email.get("body")

            )

        )



        results.append(

            {

                "email": email,

                "acknowledgement": acknowledgement

            }

        )



    return {


        "message": "Email replies checked",


        "count": len(results),


        "data": results

    }