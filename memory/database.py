from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base


DATABASE_URL = "sqlite:///memory.db"


engine = create_engine(
    DATABASE_URL,
    connect_args={
        "check_same_thread": False
    }
)


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


Base = declarative_base()


# =====================================
# Create Database Tables
# =====================================

def create_tables():

    # Import models here to avoid circular import
    from memory.models import ChatSession, ChatMessage

    Base.metadata.create_all(
        bind=engine
    )