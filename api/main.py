from fastapi import FastAPI

from api.routers.chat import router as chat_router
from tts.router import router as tts_router

from email_service.router import router as email_router

from memory.database import create_tables


# Create database tables
create_tables()


app = FastAPI(
    title="Company RAG Assistant"
)


# -------------------------
# Existing Routers
# -------------------------

app.include_router(
    chat_router
)


app.include_router(
    tts_router
)


app.include_router(
    email_router
)



# -------------------------
# Home
# -------------------------

@app.get("/")
def home():

    return {
        "message": "RAG API Running"
    }