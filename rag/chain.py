import re
from typing import Dict, Generator, List
import os
from matplotlib import text

from email_service.service import EmailService
from langchain_core.prompts import ChatPromptTemplate
from rag.guardrails import NextBridgeGuardrail
from rag.intent import IntentDetector
from rag.search.web_search import WebSearch


class RAGChain:

    def __init__(
        self,
        llm,
        retriever,
        memory,
        web_search: WebSearch
    ):
        self.llm = llm
        self.retriever = retriever
        self.memory = memory
        self.guardrail = NextBridgeGuardrail()
        self.web_search = web_search
        self.intent_detector = IntentDetector(llm)
        self.email_service = EmailService()
        self.pending_emails = {}

        # ======================================
        # Shared Prompts
        # ======================================

        self.rewrite_prompt = ChatPromptTemplate.from_template(
"""
Rewrite the user question into a complete standalone question.

Use conversation history to understand references like:
it, this, that, they, their.

Do not answer the question.
Only rewrite it.

Conversation History:

{history}

Current Question:

{question}

Standalone Question:
"""
        )

        self.doc_prompt = ChatPromptTemplate.from_template(
"""
You are a company document assistant.

Answer the question ONLY using the context below.

Rules:

1. Do not use your own knowledge.
2. Use only the provided documents.
3. Use conversation history only for references.
4. If answer is not present in context say:
"I could not find this information in the provided documents."
5. Do not mention document names.
6. Do not mention sources.
7. Return only the answer.
8. Keep the answer clear and concise.


Conversation History:

{history}


Context:

{context}


Question:

{question}


Answer:
"""
        )

        self.web_prompt = ChatPromptTemplate.from_template(
"""
You are a NextBridge company assistant.

Answer ONLY using the approved web context below.

Rules:

1. Do not use your own knowledge.
2. Use only the provided web context.
3. Do not mention sources.
4. Do not mention URLs.
5. Do not mention web search.
6. Return only the final answer.
7. Keep the answer clear and concise.

Context:

{context}

Question:

{question}

Answer:
"""
        )

        self.email_ack_prompt = ChatPromptTemplate.from_template(
"""
You are a company email assistant.

Generate a professional acknowledgement message
based ONLY on the department reply.

Rules:

1. Be polite and professional.
2. Do not create false information.
3. Do not invent names.
4. Do not use placeholders like:
   [Employee's Name]
   [Your Name]
5. Do not add a subject line.
6. Return only the email body.
7. Keep the acknowledgement short.


Previous Conversation:

{history}


Department Reply:

{reply}


Acknowledgement:
"""
        )

    def _is_valid_email(self, email: str) -> bool:
        pattern = r"^[\w\.-]+@[\w\.-]+\.\w+$"
        return re.match(pattern, email) is not None

    def _clean_email_text(self, text: str) -> str:
        text = re.sub(
            r"\[([^\]]+)\]\(mailto\\?:[^\)]+\)",
            r"\1",
            text
        )
        return text

    def _extract_email(self, text: str) -> str:
        if not text:
            return ""
        match = re.search(
            r"[\w\.-]+@[\w\.-]+\.\w+",
             text
        )
        if match:
            return match.group(0)
        return text.strip()

        

    # ===========
    # ===========================
    # Helper Methods
    # ======================================

    def _rewrite_question(
        self,
        question: str,
        history: str
    ) -> str:
        if not history:
            return question

        messages = self.rewrite_prompt.format_messages(
            history=history,
            question=question
        )

        response = self.llm.invoke(
            messages
        )

        return response.content.strip()

    def _format_docs_context(
        self,
        documents: List
    ) -> str:
        context_parts = []

        for index, doc in enumerate(
            documents,
            start=1
        ):
            context_parts.append(
                f"""
Document {index}

Content:

{doc.page_content}
"""
            )

        return (
            "\n\n--------------------\n\n"
            .join(context_parts)
        )

    def _format_web_context(
        self,
        web_results: List[Dict]
    ) -> str:
        return "\n\n".join(
            [
                f"""
Title:

{item['title']}


Content:

{item['content']}
"""
                for item in web_results
            ]
        )

    def _get_relevant_docs(
        self,
        query: str,
        threshold: float = 0.5
    ) -> List:
        documents_with_scores = (
            self.retriever.vectorstore
            .similarity_search_with_score(
                query,
                k=5
            )
        )

        documents = []

        for doc, score in documents_with_scores:
            print("SCORE:", score)

            if score < threshold:
                documents.append(doc)

        return documents

    # ======================================
    # NORMAL RAG RESPONSE
    # ======================================

    def ask(
        self,
        question: str,
        session_id: str = "default"
    ) -> str:

        # ==========================
        # Guardrail
        # ==========================

        if not self.guardrail.check(question):
            answer = self.guardrail.rejection_message()

            self.memory.add_user_message(
                session_id,
                question
            )

            self.memory.add_ai_message(
                session_id,
                answer
            )

            return answer

        # ==========================
        # History
        # ==========================

        history = self.memory.get_history(
            session_id
        )

        search_question = self._rewrite_question(
            question,
            history
        )

        # ==========================
        # Retrieve Documents
        # ==========================

        documents = self._get_relevant_docs(
            search_question
        )

        print("=" * 50)
        print(
            "Question:",
            search_question
        )
        print(
            "Documents found:",
            len(documents)
        )
        print("=" * 50)

        # ==========================
        # Web Fallback
        # ==========================

        if not documents:
            web_results = self.web_search.search(
                f"NextBridge company {search_question}"
            )

            if not web_results:
                answer = (
                    "I could not find this information "
                    "in the provided documents or approved web sources."
                )

                self.memory.add_user_message(
                    session_id,
                    question
                )

                self.memory.add_ai_message(
                    session_id,
                    answer
                )

                return answer

            web_context = self._format_web_context(
                web_results
            )

            messages = self.web_prompt.format_messages(
                context=web_context,
                question=question
            )

        else:
            context = self._format_docs_context(
                documents
            )

            messages = self.doc_prompt.format_messages(
                history=history,
                context=context,
                question=question
            )

        response = self.llm.invoke(
            messages
        )

        answer = response.content

        self.memory.add_user_message(
            session_id,
            question
        )

        self.memory.add_ai_message(
            session_id,
            answer
        )

        return answer

    # ======================================
    # STREAMING RAG RESPONSE
    # ======================================

    def stream(
        self,
        question: str,
        session_id: str = "default"
    ) -> Generator[str, None, None]:
        if question.lower().strip() in [
            "send it",
            "send the email",
            "send",
            "yes",
            "please send it",
            "please send the email"
        ]:
             pending_email = self.pending_emails.get(
                 session_id
            )
             if pending_email:
                 self.email_service.send_email(
                     to_email=pending_email["receiver"],
                     subject=pending_email["subject"],
                     body=pending_email["body"]
                )
                 yield "✅ Email sent successfully."
                 del self.pending_emails[session_id]
                 return
    
        intent = self.intent_detector.detect(question)
        print("=" * 50)
        print("INTENT:", intent)
        print("=" * 50)
        
        if intent.get("action") == "send_email":
            pending_email = self.pending_emails.get(
                 session_id
            
            )
            if pending_email:
                receiver = pending_email["receiver"]
                
            else:
                 receiver = self._extract_email(
                    intent.get("receiver") or question
                )
            if not self._is_valid_email(receiver):
                 yield (
                     "Please provide a valid recipient email address."
                    )
                 return
            draft = self.generate_email_draft (
                question,
                session_id,
                intent.get("topic")
          )

            self.pending_emails[session_id] = {
                "receiver": receiver,
                "subject": draft["subject"],
                "body": draft["body"]
            }

            yield (
                "📧 Email Draft\n\n"
                f"To: {receiver}\n\n"
                f"Subject: {draft['subject']}\n\n"
                f"{draft['body']}\n\n"
                "Do you want me to send this email?"
            )

            return
        
        # Guardrail
        if not self.guardrail.check(question):
            answer = self.guardrail.rejection_message()

            self.memory.add_user_message(
                session_id,
                question
            )

            self.memory.add_ai_message(
                session_id,
                answer
            )

            yield answer
            return

        # Conversation history
        history = self.memory.get_history(
            session_id
        )

        search_question = self._rewrite_question(
            question,
            history
        )

        # Retrieve documents
        documents = self._get_relevant_docs(
            search_question
        )

        # ==========================
        # Tavily fallback
        # ==========================

        if not documents:
            web_results = self.web_search.search(
                f"NextBridge company {search_question}"
            )

            if not web_results:
                answer = (
                    "I could not find this information "
                    "in the provided documents or approved web sources."
                )

                self.memory.add_user_message(
                    session_id,
                    question
                )

                self.memory.add_ai_message(
                    session_id,
                    answer
                )

                yield answer
                return

            web_context = self._format_web_context(
                web_results
            )

            messages = self.web_prompt.format_messages(
                context=web_context,
                question=question
            )

        else:
            context = self._format_docs_context(
                documents
            )

            messages = self.doc_prompt.format_messages(
                history=history,
                context=context,
                question=question
            )

        # ==========================
        # Stream response
        # ==========================

        full_answer = ""

        for chunk in self.llm.stream(messages):
            if chunk.content:
                full_answer += chunk.content
                yield chunk.content

        self.memory.add_user_message(
            session_id,
            question
        )

        self.memory.add_ai_message(
            session_id,
            full_answer
        )

    # ======================================
    # EMAIL DRAFT GENERATION
    # ======================================

    def generate_email_draft(
        self,
        question: str,
        session_id: str = "default",
        topic: str = None
    ) -> Dict[str, str]:

        if not self.guardrail.check(question):
            return {
                "subject": "Request",
                "body": self.guardrail.rejection_message()
            }
        search_query = topic if topic else question
        documents = self._get_relevant_docs(
            search_query
        )
        sender_name = os.getenv(
             "EMAIL_NAME",
             ""
            )
        context = (
            "\n\n".join(
                [
                    doc.page_content
                    for doc in documents
                ]
            )
            if documents
            else "No additional company information available."
        )

        email_prompt = ChatPromptTemplate.from_template(
"""
You are a professional email writer.

Create a professional email using ONLY the company information below.

Return ONLY this format.

Subject:
<subject>

Body:
<body>

Company Information:

{context}

User Request:

{question}

End the email with:
Regards,
{sender_name}
"""
)
        

        messages = email_prompt.format_messages(
            context=context,
            question=question,
            sender_name=sender_name
        )

        response = self.llm.invoke(
            messages
        )

        draft = response.content

        subject = "Company Information"
        body = draft

        if "Subject:" in draft and "Body:" in draft:
            parts = draft.split(
                "Body:",
                1
            )

            subject = (
                parts[0]
                .replace(
                    "Subject:",
                    ""
                )
                .strip()
            )

            body = parts[1].strip()

        return {
            "subject": subject,
            "body": body
        }

    # ======================================
    # EMAIL ACKNOWLEDGEMENT
    # ======================================

    def generate_email_acknowledgement(
        self,
        email_reply: str,
        session_id: str = "email"
    ) -> str:

        history = self.memory.get_history(
            session_id
        )

        messages = self.email_ack_prompt.format_messages(
            history=history,
            reply=email_reply
        )

        response = self.llm.invoke(
            messages
        )

        acknowledgement = response.content.strip()

        self.memory.add_user_message(
            session_id,
            email_reply
        )

        self.memory.add_ai_message(
            session_id,
            acknowledgement
        )

        return acknowledgement