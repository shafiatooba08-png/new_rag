from langchain_core.prompts import ChatPromptTemplate
import json
import re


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

Return ONLY JSON. Do not use markdown code fences. Do not add any explanation.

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

        raw = response.content.strip()

        # Remove markdown code fences if the LLM wrapped the JSON in them
        # e.g. ```json { ... } ``` or ``` { ... } ```
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?", "", raw)
            raw = re.sub(r"```$", "", raw)
            raw = raw.strip()

        try:

            result = json.loads(raw)

            if "action" not in result:
                return {"action": "chat"}

            return result

        except Exception as e:

            print("Intent detection JSON parse failed:", e, "| raw response:", raw)

            return {
                "action": "chat"
            }