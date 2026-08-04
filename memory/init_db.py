from memory.database import engine, Base
from memory.models import ChatSession, ChatMessage


Base.metadata.create_all(
    bind=engine
)


print("Memory database created")