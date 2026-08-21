from langchain_core.prompts import ChatPromptTemplate


class NextBridgeGuardrail:

    def __init__(self, llm):
        self.llm = llm

        self.prompt = ChatPromptTemplate.from_template(
            """
You are a topic classifier for a company assistant that answers
questions using NextBridge company documents.

Decide if the question below is ON-TOPIC or OFF-TOPIC.

ON-TOPIC means the question is related to ANY information that
could reasonably be contained in NextBridge company documents,
including but not limited to:

- NextBridge company information
- company services and solutions
- software development
- web and mobile development
- technology and technical capabilities
- IT consulting
- digital transformation
- products and offerings
- industries and business domains
- projects and clients
- company policies and procedures
- HR policies and employee information
- benefits, leave, insurance and provident fund
- teams, departments and company operations

OFF-TOPIC means the question is unrelated to NextBridge
or its company documents, such as general knowledge,
unrelated companies, personal chit-chat, or unrelated
coding/help requests.

Important:
If the question mentions NextBridge or asks about something
that could reasonably be found in NextBridge company documents,
classify it as ON-TOPIC.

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