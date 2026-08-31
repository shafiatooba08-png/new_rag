from memory.database import SessionLocal
from memory.models import ChatMessage, ChatSession


class MemoryStorage:

    def __init__(self):

        self.db = SessionLocal()



    def create_session(
        self,
        session_id
    ):

        # Check if session already exists
        existing_session = (
            self.db.query(ChatSession)
            .filter(
                ChatSession.session_id == session_id
            )
            .first()
        )


        # Return existing session
        # instead of creating duplicate
        if existing_session:

            return existing_session



        # Create new session
        session = ChatSession(
            session_id=session_id
        )


        self.db.add(session)

        self.db.commit()

        self.db.refresh(session)


        return session




    def get_history(
        self,
        session_id,
        limit=10
    ):

        messages = (
            self.db.query(ChatMessage)
            .filter(
                ChatMessage.session_id == session_id
            )
            .order_by(
                ChatMessage.created_at.desc()
            )
            .limit(limit)
            .all()
        )

        messages.reverse()

        history = []


        for message in messages:

            history.append(
                f"{message.role}: {message.content}"
            )


        return "\n".join(history)




    def add_user_message(
        self,
        session_id,
        message
    ):


        chat = ChatMessage(
            session_id=session_id,
            role="user",
            content=message
        )


        self.db.add(chat)

        self.db.commit()




    def add_ai_message(
        self,
        session_id,
        message
    ):


        chat = ChatMessage(
            session_id=session_id,
            role="assistant",
            content=message
        )


        self.db.add(chat)

        self.db.commit()