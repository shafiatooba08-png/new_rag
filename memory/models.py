from sqlalchemy import (
    Column,
    Integer,
    String,
    Text,
    DateTime
)

from datetime import datetime

from memory.database import Base


class ChatSession(Base):

    __tablename__ = "chat_sessions"


    id = Column(
        Integer,
        primary_key=True
    )


    session_id = Column(
        String,
        unique=True,
        nullable=False
    )


    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )



class ChatMessage(Base):

    __tablename__ = "chat_messages"


    id = Column(
        Integer,
        primary_key=True
    )


    session_id = Column(
        String,
        nullable=False
    )


    role = Column(
        String,
        nullable=False
    )


    content = Column(
        Text,
        nullable=False
    )


    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )