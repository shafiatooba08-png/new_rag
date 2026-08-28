from typing import TypedDict, Optional, List, Dict, Any


class RAGState(TypedDict, total=False):
    question: str
    session_id: str
    history: str
    search_question: str
    sub_questions: List[str] 
    documents: List[Any]
    context: str
    web_results: List[Dict]
    intent: Dict[str, Any]
    receiver: str
    email_subject: str
    email_body: str
    is_email_confirmation: bool
    answer: str
    route: str

    # --- CRAG / Self-RAG / adaptive routing additions ---
    grade: str
    retry_count: int
    critique: str
    critique_retry_count: int
    query_complexity: str