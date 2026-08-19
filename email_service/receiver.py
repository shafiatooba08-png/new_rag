import imapclient
import pyzmail

from rag.graph import generate_email_acknowledgement


class EmailReceiver:


    def __init__(
        self,
        llm=None,
        memory=None
    ):

        self.llm = llm
        self.memory = memory

        # Replace these with your real credentials
        self.email = "your_company_email@gmail.com"
        self.password = "your_app_password"

        self.imap_server = "imap.gmail.com"



    # =====================================
    # Check New Email Replies
    # =====================================

    def check_replies(self):

        replies = []


        try:

            mail = imapclient.IMAPClient(
                self.imap_server,
                ssl=True
            )


            mail.login(
                self.email,
                self.password
            )


            mail.select_folder(
                "INBOX"
            )


            messages = mail.search(
                [
                    "UNSEEN"
                ]
            )


            for uid in messages:


                raw_message = mail.fetch(
                    uid,
                    [
                        "RFC822"
                    ]
                )


                email_message = pyzmail.PyzMessage.factory(
                    raw_message[uid][b"RFC822"]
                )


                subject = (
                    email_message.get_subject()
                    or "No Subject"
                )


                sender_list = email_message.get_addresses(
                    "from"
                )


                sender = ""


                if sender_list:

                    sender = sender_list[0][1]



                body = ""



                # Read plain text email

                if email_message.text_part:


                    charset = (
                        email_message.text_part.charset
                        or "utf-8"
                    )


                    body = (
                        email_message
                        .text_part
                        .get_payload()
                        .decode(
                            charset,
                            errors="ignore"
                        )
                    )



                # Read HTML email

                elif email_message.html_part:


                    charset = (
                        email_message.html_part.charset
                        or "utf-8"
                    )


                    body = (
                        email_message
                        .html_part
                        .get_payload()
                        .decode(
                            charset,
                            errors="ignore"
                        )
                    )



                replies.append(

                    {
                        "sender": sender,

                        "subject": subject,

                        "body": body
                    }

                )



                # Mark email as read

                mail.add_flags(

                    uid,

                    [
                        "\\Seen"
                    ]

                )



            mail.logout()



        except Exception as e:


            print(
                "Email checking error:",
                str(e)
            )


            # Return empty list
            # because router expects a list

            return []



        return replies





    # =====================================
    # Process Received Reply
    # =====================================


    def process_reply(
        self,
        from_email,
        subject,
        body
    ):


        reply_data = {


            "sender": from_email,


            "subject": subject,


            "body": body,


            "status": "received"

        }



        # Generate acknowledgement using RAG (LangGraph version)

        if self.llm and self.memory:


            acknowledgement = generate_email_acknowledgement(

                self.llm,

                self.memory,

                body

            )


        else:


            acknowledgement = (

                "Your request has been received successfully. "
                "The concerned department will review it "
                "and update you shortly."

            )



        return {


            "reply": reply_data,


            "acknowledgement": acknowledgement

        }