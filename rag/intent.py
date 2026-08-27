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
- User wants information or an answer (asking a question).

2. send_email
- User wants an email written and sent on their behalf, to HR,
  manager, department, or any person, for ANY personal purpose
  (leave request, complaint, informing someone, asking for
  something, etc.) — not just leave.

If action is "send_email", also extract:
- "receiver": who the email is addressed to (e.g. "HR", an email address)
- "reason": the personal reason/purpose the user gave, in their own
  words. If no specific reason was given, use an empty string.

Return ONLY JSON. Do not use markdown code fences. Do not add any explanation.

Examples:

User:
What is the leave policy?

Output:
{{
    "action": "chat"
}}


User:
I have high fever, write an email to HR for sick leave.

Output:
{{
    "action": "send_email",
    "receiver": "HR",
    "reason": "I have high fever and need to take sick leave"
}}


User:
Email my manager that I will be late today because of traffic.

Output:
{{
    "action": "send_email",
    "receiver": "manager",
    "reason": "will be late today because of traffic"
}}


User message:

{question}

JSON:
"""
        )

    def detect(self, question: str):

        messages = self.prompt.format_messages(question=question)
        response = self.llm.invoke(messages)
        raw = response.content.strip()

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
            return {"action": "chat"}