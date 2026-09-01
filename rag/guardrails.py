from langchain_core.prompts import ChatPromptTemplate


class NextBridgeGuardrail:

    def __init__(self, llm):
        self.llm = llm

        self.prompt = ChatPromptTemplate.from_template(
    """
You are a topic classifier for a company assistant that answers
questions using NextBridge company documents.

Decide if the question below is ON-TOPIC, OFF-TOPIC, or GREETING.

GREETING means the message is only a greeting or social pleasantry
with no actual question or request in it, for example:
- "hi", "hello", "hey", "hy"
- "assalam o alaikum", "salam"
- "good morning", "good evening"
- "how are you"

If the message contains a greeting AND a real question together
(e.g. "hi, what is the leave policy?"), classify it as ON-TOPIC or
OFF-TOPIC based on the question part, NOT as GREETING.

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
- medical, health, or surgery-related costs and coverage
- writing or sending emails on behalf of the employee

Examples of ON-TOPIC questions:
- "What is the sick leave policy?"
- "Write an email to HR about my leave request"
- "What is the maximum cost covered for cataract surgery?"
- "Who is the head of HR department?"

OFF-TOPIC means the question is unrelated to NextBridge
or its company documents, such as general knowledge,
unrelated companies, personal chit-chat, or unrelated
coding/help requests.

Important:
If the question mentions NextBridge, asks about company policies,
benefits, HR matters, or requests sending/drafting an email on the
employee's behalf, classify it as ON-TOPIC.

Answer with ONLY one word: "on_topic", "off_topic", or "greeting".
Do not explain. Do not add anything else.

Question:

{question}

Answer:
"""
)
        

    def classify(self, question):
        """Returns one of: 'on_topic', 'off_topic', 'greeting'."""
        messages = self.prompt.format_messages(question=question)
        response = self.llm.invoke(messages)
        result = response.content.strip().lower()
        if "greeting" in result:
            return "greeting"
        if "on_topic" in result:
            return "on_topic"
        return "off_topic"

    def check(self, question):
        """Backward-compatible bool check — True only for on_topic."""
        return self.classify(question) == "on_topic"

    def rejection_message(self):
        return (
            "I can only answer questions related "
            "to NextBridge company documents."
        )

    def greeting_message(self):
        return (
            "Hi! I'm the NextBridge company assistant. "
            "I can help with NextBridge policies, HR, benefits, "
            "projects, and other company-related questions "
            " what would you like to know?"
        )