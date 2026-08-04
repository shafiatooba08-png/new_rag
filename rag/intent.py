from langchain_core.prompts import ChatPromptTemplate
import json


class IntentDetector:

    def __init__(self, llm):

        self.llm = llm


        self.prompt = ChatPromptTemplate.from_template(
            """
You are an intent classifier for a company AI assistant.

Classify the user's request into one of these actions:

1. chat
- User wants information or an answer.

2. send_email
- User wants to send an email, contact HR, manager, department, or any person.

Return ONLY JSON.

Examples:

User:
What is the leave policy?

Output:
{{
    "action": "chat"
}}


User:
Send an email to HR asking about leave policy.

Output:
{{
    "action": "send_email",
    "receiver": "HR",
    "topic": "leave policy"
}}


User message:

{question}

JSON:
"""
        )


    def detect(self, question: str):

        messages = self.prompt.format_messages(
            question=question
        )


        response = self.llm.invoke(
            messages
        )


        try:

            return json.loads(
                response.content
            )

        except Exception:

            return {
                "action": "chat"
            }