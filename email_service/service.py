import os
import smtplib

from email.message import EmailMessage
from dotenv import load_dotenv



load_dotenv()


class EmailService:

    def __init__(self):

        self.email = os.getenv("EMAIL_ADDRESS")
        self.password = os.getenv("EMAIL_PASSWORD")
        self.smtp_server = os.getenv("SMTP_SERVER")
        self.smtp_port = int(os.getenv("SMTP_PORT"))


    def send_email(
        self,
        to_email: str,
        subject: str,
        body: str
    ):

        message = EmailMessage()

        message["From"] = self.email
        message["To"] = to_email
        message["Subject"] = subject

        message.set_content(body)


        with smtplib.SMTP(
            self.smtp_server,
            self.smtp_port
        ) as server:

            server.starttls()

            server.login(
                self.email,
                self.password
            )

            server.send_message(message)


        return {
            "message": "Email sent successfully."
        }