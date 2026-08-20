from langchain_core.prompts import ChatPromptTemplate

class NextBridgeGuardrail:

    def __init__(self, llm):
        self.llm = llm

        self.prompt = ChatPromptTemplate.from_template(
            """
You are a topic classifier for a company assistant that only
answers questions about NextBridge -- its HR policies, employee
handbook, benefits, leave rules, provident fund, insurance,
company procedures, and similar internal company topics.

Decide if the question below is ON-TOPIC (about NextBridge /
company / HR matters) or OFF-TOPIC (anything else, e.g. general
knowledge, other companies, personal chit-chat, coding help).

Answer with ONLY one word: "on_topic" or "off_topic".
Do not explain. Do not add anything else.

Question:

{question}

Answer:
"""
        )

    def check(self, question):
        messages = self.prompt.format_messages(question=question)
        response = self.llm.invoke(messages)
        result = response.content.strip().lower()
        return "on_topic" in result

    def rejection_message(self):
        return (
            "I can only answer questions related "
            "to NextBridge company documents."
        )